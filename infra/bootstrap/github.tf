# GitHub Actions 以 OIDC 換取短效憑證，不使用 service account 金鑰。

resource "google_iam_workload_identity_pool" "github" {
  workload_identity_pool_id = "github-actions"
  display_name              = "GitHub Actions"

  depends_on = [google_project_service.this]
}

resource "google_iam_workload_identity_pool_provider" "github" {
  workload_identity_pool_id          = google_iam_workload_identity_pool.github.workload_identity_pool_id
  workload_identity_pool_provider_id = "github"
  display_name                       = "GitHub"

  attribute_mapping = {
    "google.subject"       = "assertion.sub"
    "attribute.repository" = "assertion.repository"
    "attribute.ref"        = "assertion.ref"
  }
  attribute_condition = "assertion.repository == \"${var.github_repository}\""

  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }
}

locals {
  github_principal = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github.name}"
}

# --- planner：PR 上執行 terraform plan，唯讀 ---

resource "google_service_account" "planner" {
  account_id   = "isrc-bot-planner"
  display_name = "isrc-rag-bot GitHub Actions (plan)"

  depends_on = [google_project_service.this]
}

resource "google_service_account_iam_member" "planner_github" {
  service_account_id = google_service_account.planner.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "${local.github_principal}/attribute.repository/${var.github_repository}"
}

resource "google_project_iam_member" "planner_run" {
  project = var.project_id
  role    = "roles/run.viewer"
  member  = google_service_account.planner.member
}

# --- deployer：推送 image 並 apply，僅限 main ---

resource "google_service_account" "deployer" {
  account_id   = "isrc-bot-deployer"
  display_name = "isrc-rag-bot GitHub Actions (deploy)"

  depends_on = [google_project_service.this]
}

# provider 的 attribute_condition 已限定 repository，這裡再限定分支。
resource "google_service_account_iam_member" "deployer_github" {
  service_account_id = google_service_account.deployer.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "${local.github_principal}/attribute.ref/refs/heads/main"
}

# 需要 admin 才能設定服務的公開存取（run.services.setIamPolicy）。
resource "google_project_iam_member" "deployer_run" {
  project = var.project_id
  role    = "roles/run.admin"
  member  = google_service_account.deployer.member
}

resource "google_service_account_iam_member" "deployer_act_as_runtime" {
  service_account_id = google_service_account.runtime.name
  role               = "roles/iam.serviceAccountUser"
  member             = google_service_account.deployer.member
}

resource "google_artifact_registry_repository_iam_member" "deployer_push" {
  repository = google_artifact_registry_repository.images.name
  location   = google_artifact_registry_repository.images.location
  role       = "roles/artifactregistry.writer"
  member     = google_service_account.deployer.member
}

# --- State 存取 ---

resource "google_storage_bucket_iam_member" "state_read" {
  for_each = {
    planner  = google_service_account.planner.member
    deployer = google_service_account.deployer.member
  }

  bucket = google_storage_bucket.tfstate.name
  role   = "roles/storage.objectViewer"
  member = each.value
}

# deployer 只能寫入 app 的 state，不能改動 bootstrap 的 state。
resource "google_storage_bucket_iam_member" "deployer_state_write" {
  bucket = google_storage_bucket.tfstate.name
  role   = "roles/storage.objectUser"
  member = google_service_account.deployer.member

  condition {
    title      = "app-state-only"
    expression = "resource.name.startsWith(\"projects/_/buckets/${google_storage_bucket.tfstate.name}/objects/app/\")"
  }
}
