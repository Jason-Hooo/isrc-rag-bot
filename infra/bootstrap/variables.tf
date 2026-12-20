variable "project_id" {
  description = "GCP 專案 ID（非專案名稱）"
  type        = string
}

variable "region" {
  description = "Artifact Registry 與 state bucket 的區域"
  type        = string
  default     = "asia-east1"
}

variable "github_repository" {
  description = "允許部署的 GitHub repository（owner/name，大小寫需與 GitHub 相同）"
  type        = string
  default     = "Jason-Hooo/isrc-rag-bot"
}
