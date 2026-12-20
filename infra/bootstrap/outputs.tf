output "workload_identity_provider" {
  description = "GitHub repository variable GCP_WORKLOAD_IDENTITY_PROVIDER 的值"
  value       = google_iam_workload_identity_pool_provider.github.name
}

output "runtime_service_account_email" {
  description = "需在 Google Sheet 加為編輯者的帳號"
  value       = google_service_account.runtime.email
}

# 由 infra/app 讀取：環境變數名稱 => secret ID
output "secret_env" {
  value = { for id, env in local.secrets : env => google_secret_manager_secret.app[id].secret_id }
}
