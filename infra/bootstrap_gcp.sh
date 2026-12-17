#!/usr/bin/env bash
set -euo pipefail

export PROJECT_ID="my-poc-project-517719"
export REGION="us-central1" # Eligible for Always Free Tier
export REPO_NAME="ai-pocs"
export SERVICE_NAME="poc-template-api"
export GITHUB_REPO="kiran2906/ai-architect-poc-template"

gcloud config set project "$PROJECT_ID"

# 1. Enable required APIs
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com \
  iamcredentials.googleapis.com

# 2. Create Artifact Registry Docker repository
gcloud artifacts repositories create "$REPO_NAME" \
  --repository-format=docker \
  --location="$REGION" \
  --description="Weekly AI POC containers"

# 3. Store GEMINI_API_KEY in Secret Manager (Free tier: up to 6 active secret versions)
printf "%s" "" | gcloud secrets create gemini-api-key --data-file=-

# 4. Create dedicated least-privilege runtime Service Account for Cloud Run
gcloud iam service-accounts create poc-runner-sa \
  --display-name="Cloud Run AI POC Runtime SA"

export RUNNER_SA="poc-runner-sa@${PROJECT_ID}.iam.gserviceaccount.com"

gcloud secrets add-iam-policy-binding gemini-api-key \
  --member="serviceAccount:${RUNNER_SA}" \
  --role="roles/secretmanager.secretAccessor"

# 5. Create CI/CD Deployer Service Account + Workload Identity Federation (Keyless GitHub Auth)
gcloud iam service-accounts create github-deployer-sa \
  --display-name="GitHub Actions Cloud Run Deployer"

export DEPLOYER_SA="github-deployer-sa@${PROJECT_ID}.iam.gserviceaccount.com"

for ROLE in roles/run.admin roles/artifactregistry.writer roles/iam.serviceAccountUser; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${DEPLOYER_SA}" \
    --role="$ROLE"
done

gcloud iam workload-identity-pools create "github-pool" \
  --location="global" \
  --display-name="GitHub Actions Pool"

export POOL_ID=$(gcloud iam workload-identity-pools describe "github-pool" \
  --location="global" --format="value(name)")

gcloud iam workload-identity-pools providers create-oidc "github-provider" \
  --location="global" \
  --workload-identity-pool="github-pool" \
  --display-name="GitHub Provider" \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
  --attribute-condition="assertion.repository == '${GITHUB_REPO}'" \
  --issuer-uri="https://token.actions.githubusercontent.com"

gcloud iam service-accounts add-iam-policy-binding "$DEPLOYER_SA" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/${POOL_ID}/attribute.repository/${GITHUB_REPO}"

echo "WIF Provider Resource Name (copy to GitHub Secrets):"
gcloud iam workload-identity-pools providers describe "github-provider" \
  --location="global" --workload-identity-pool="github-pool" --format="value(name)"
