data "terraform_remote_state" "bootstrap" {
  backend = "gcs"

  config = {
    bucket = "${var.project_id}-tfstate"
    prefix = "bootstrap"
  }
}

locals {
  bootstrap = data.terraform_remote_state.bootstrap.outputs

  env = {
    GOOGLE_CLOUD_PROJECT  = var.project_id
    GOOGLE_CLOUD_LOCATION = var.vertex_location
    GOOGLE_SHEET_NAME     = var.google_sheet_name
    GOOGLE_WORKSHEET_NAME = var.google_worksheet_name
  }
}

resource "google_cloud_run_v2_service" "app" {
  name                = var.service_name
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = true

  template {
    service_account = local.bootstrap.runtime_service_account_email

    # WebSocket 連線算一個 request，逾時即斷線，因此設為 Cloud Run 上限。
    timeout                          = "3600s"
    session_affinity                 = true
    max_instance_request_concurrency = 80

    scaling {
      min_instance_count = var.min_instances
      max_instance_count = var.max_instances
    }

    containers {
      image = var.image

      ports {
        container_port = 8000
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
        cpu_idle          = true
        startup_cpu_boost = true
      }

      # app 連上 Qdrant 後才會開始監聽，最多等待 240 秒。
      startup_probe {
        period_seconds    = 5
        timeout_seconds   = 3
        failure_threshold = 48
        http_get {
          path = "/"
        }
      }

      dynamic "env" {
        for_each = local.env
        content {
          name  = env.key
          value = env.value
        }
      }

      dynamic "env" {
        for_each = local.bootstrap.secret_env
        content {
          name = env.key
          value_source {
            secret_key_ref {
              secret  = env.value
              version = "latest"
            }
          }
        }
      }
    }
  }

  traffic {
    type    = "TRAFFIC_TARGET_ALLOCATION_TYPE_LATEST"
    percent = 100
  }
}

resource "google_cloud_run_v2_service_iam_member" "public" {
  name     = google_cloud_run_v2_service.app.name
  location = google_cloud_run_v2_service.app.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}
