# GCP Deployment

服務跑在 Cloud Run（`asia-east1`），以 Terraform 管理，分兩層：

- **`bootstrap/`**：API、state bucket、Artifact Registry、Secret Manager、service account 與 GitHub OIDC。專案擁有者在本機 apply，只需做一次。
- **`app/`**：Cloud Run 服務。合併到 `main` 後，由 `deploy.yml` 自動 apply（只改文件時不會觸發）。

## 首次設定

需要 `gcloud`、Terraform 1.17 以上，以及綁定帳單帳戶的 Google Cloud project。

```bash
PROJECT_ID=<your-project-id>
gcloud init
gcloud auth application-default login
gcloud storage buckets create gs://$PROJECT_ID-tfstate --project=$PROJECT_ID --location=asia-east1

terraform -chdir=infra/app init -backend-config="bucket=$PROJECT_ID-tfstate"

cd infra/bootstrap
terraform init -backend-config="bucket=$PROJECT_ID-tfstate"
terraform apply -var="project_id=$PROJECT_ID"
```

apply 後：

1. 寫入 secret 的值（不經過 Terraform state）：
   ```bash
   for s in jinaai-api-key qdrant-url qdrant-api-key; do
     read -rsp "$s: " v; echo; printf %s "$v" | gcloud secrets versions add $s --data-file=- --project=$PROJECT_ID
   done
   ```
2. 將輸出的 `runtime_service_account_email` 加為對話紀錄 Google Sheet 的編輯者。
3. 在 GitHub repository 的 Settings → Variables 設定 `GCP_PROJECT_ID` 與 `GCP_WORKLOAD_IDENTITY_PROVIDER`（取自 `terraform apply` 輸出的 `workload_identity_provider`）。

## 日常部署

- **PR**：`ci.yml` 跑測試、Terraform 檢查並試建 image；改到 `infra/app/` 時，`terraform-plan.yml` 會以唯讀的 planner 帳號執行 plan。
- **合併到 `main`**：`deploy.yml` 建置 image、smoke test、以 digest 推送到 Artifact Registry，再由 deployer 帳號 `terraform apply` 並以 `curl` 確認網址可連線。
- 尚未設定 `GCP_PROJECT_ID` 時，部署步驟會自動略過。

CI 透過 Workload Identity Federation 取得短效憑證，不使用 service account 金鑰；deployer 帳號只接受 `main` 分支，且只能寫入 `app/` 的 state。

## 常見操作

- **調整服務設定**（instance 數、Sheet 名稱等）：修改 [`app/variables.tf`](app/variables.tf) 後開 PR。
- **更新 secret**：再執行一次 `gcloud secrets versions add`，下次部署時生效。
- **回復版本**：Artifact Registry 至少保留最近 10 個 image；在 Cloud Run 主控台把流量切回舊 revision，或 revert commit 後重新部署。
- **修改 `bootstrap/`**：只能由專案擁有者在本機 apply，CI 沒有權限。
