variable "project_id" {
  description = "GCP 專案 ID（非專案名稱）"
  type        = string
}

variable "image" {
  description = "要部署的 image，由 CI 以 digest 指定"
  type        = string
}

variable "region" {
  description = "Cloud Run 區域"
  type        = string
  default     = "asia-east1"
}

variable "service_name" {
  description = "Cloud Run 服務名稱；改名會改變網址"
  type        = string
  default     = "isrc-rag-bot"
}

variable "vertex_location" {
  description = "執行 Gemini 的 Vertex AI 區域"
  type        = string
  default     = "us-central1"
}

variable "google_sheet_name" {
  description = "對話紀錄的 Google Sheet 名稱"
  type        = string
  default     = "原資智慧服務 AI 機器人回覆蒐集表"
}

variable "google_worksheet_name" {
  description = "對話紀錄寫入的工作表（分頁）名稱"
  type        = string
  default     = "第六版 RAG"
}

variable "min_instances" {
  description = "最少 instance 數；設為 1 可避免冷啟動，但會持續計費"
  type        = number
  default     = 0
}

variable "max_instances" {
  description = "最多 instance 數。對話狀態存在記憶體中，調高前需確認使用者重連的影響"
  type        = number
  default     = 1
}
