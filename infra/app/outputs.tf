output "url" {
  description = "服務網址"
  value       = google_cloud_run_v2_service.app.uri
}

# PR 的 plan 以目前部署的 image 比對，避免出現無關的差異。
output "image" {
  description = "目前部署的 image"
  value       = var.image
}
