# 需要高權限、很少變動的基礎資源，由專案擁有者在本機 apply。
# CI 只管理 infra/app，因此不需要修改 IAM 的權限。

locals {
  services = [
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudresourcemanager.googleapis.com",
    "drive.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "sheets.googleapis.com",
    "sts.googleapis.com",
  ]

  # secret ID => 環境變數名稱。值以 gcloud 寫入，不會進入 Terraform state。
  secrets = {
    "jinaai-api-key" = "JINAAI_API_KEY"
    "qdrant-url"     = "QDRANT_URL"
    "qdrant-api-key" = "QDRANT_API_KEY"
  }
}

resource "google_project_service" "this" {
  for_each = toset(local.services)

  service            = each.value
  disable_on_destroy = false
}

# --- Terraform state ---

# bucket 必須先存在才能 init backend，因此先以 gcloud 建立，再匯入管理。
import {
  to = google_storage_bucket.tfstate
  id = "${var.project_id}-tfstate"
}

resource "google_storage_bucket" "tfstate" {
  name                        = "${var.project_id}-tfstate"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      num_newer_versions = 20
      with_state         = "ARCHIVED"
    }
    action {
      type = "Delete"
    }
  }

  lifecycle {
    prevent_destroy = true
  }
}

# --- Container images ---

resource "google_artifact_registry_repository" "images" {
  repository_id = "isrc-rag-bot"
  location      = var.region
  format        = "DOCKER"

  cleanup_policies {
    id     = "delete-old"
    action = "DELETE"
    condition {
      older_than = "2592000s" # 30 天
    }
  }

  # KEEP 優先於 DELETE，確保隨時有版本可以回復。
  cleanup_policies {
    id     = "keep-recent"
    action = "KEEP"
    most_recent_versions {
      keep_count = 10
    }
  }

  depends_on = [google_project_service.this]
}

# --- Secrets ---

resource "google_secret_manager_secret" "app" {
  for_each = local.secrets

  secret_id = each.key

  replication {
    auto {}
  }

  depends_on = [google_project_service.this]
}

# --- Cloud Run 執行身分 ---

resource "google_service_account" "runtime" {
  account_id   = "isrc-bot-runtime"
  display_name = "isrc-rag-bot Cloud Run runtime"

  depends_on = [google_project_service.this]
}

resource "google_project_iam_member" "runtime_vertex_ai" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = google_service_account.runtime.member
}

resource "google_secret_manager_secret_iam_member" "runtime" {
  for_each = google_secret_manager_secret.app

  secret_id = each.value.id
  role      = "roles/secretmanager.secretAccessor"
  member    = google_service_account.runtime.member
}
