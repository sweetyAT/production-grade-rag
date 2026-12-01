# Kubernetes deployment (local, with kind)

Runs the API and the chat UI as two Deployments in a `rag` namespace. Qdrant (Qdrant Cloud) and
Postgres (Neon) stay external, exactly as in Docker Compose and on Render.

```
k8s/
├── namespace.yaml      namespace "rag"
├── configmap.yaml      non-secret settings (feature switches)
├── api.yaml            API Deployment + Service (liveness /health, readiness /ready, non-root, limits)
├── ui.yaml             Streamlit Deployment + Service
├── hpa.yaml            HorizontalPodAutoscaler for the API (1-3 pods at 70 % CPU)
└── kustomization.yaml  applies everything with `kubectl apply -k k8s/`
```

## Steps (Windows PowerShell, Docker Desktop running)

```powershell
# 1. Tools (once): kind and kubectl
winget install Kubernetes.kind
winget install Kubernetes.kubectl

# 2. Cluster
kind create cluster --name rag

# 3. Build the image and load it into the cluster (no registry needed)
docker build -t production-grade-rag:latest .
kind load docker-image production-grade-rag:latest --name rag

# 4. Namespace + secrets from your local .env (the Secret is created in the cluster, never committed)
kubectl apply -f k8s/namespace.yaml
kubectl create secret generic rag-secrets --from-env-file=.env -n rag

# 5. Everything else
kubectl apply -k k8s/
kubectl get pods -n rag -w          # wait until both pods are READY 1/1

# 6. Open the app
kubectl port-forward svc/rag-ui 8501:8501 -n rag      # chat UI: http://localhost:8501
kubectl port-forward svc/rag-api 8000:8000 -n rag     # API docs: http://localhost:8000/docs (second terminal)
```

Optional, for the autoscaler (kind needs `--kubelet-insecure-tls`):
```powershell
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl patch deployment metrics-server -n kube-system --type=json -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
kubectl get hpa -n rag
```

Update after a code change: rebuild, `kind load docker-image ...` again, then
`kubectl rollout restart deployment/rag-api deployment/rag-ui -n rag`.

Pause / resume the cluster: `docker stop rag-control-plane` / `docker start rag-control-plane`.
Clean up: `kind delete cluster --name rag`.

## Troubleshooting

- **The browser shows an old version of the app or `kubectl port-forward` fails with "address already in use"**:
  something else holds port 8000 or 8501, often the Docker Compose containers, which Docker Desktop
  restarts automatically, or a local uvicorn/Streamlit. Check with
  `Get-NetTCPConnection -LocalPort 8000,8501 -State Listen`, stop them (`docker compose down`, Ctrl+C),
  then start the port-forwards again.
- **Did the question reach the cluster?** `kubectl logs deploy/rag-api -n rag | Select-String "POST"`.
- **Pod not ready:** `kubectl describe pod -n rag <pod>` shows failing probes; `/ready` fails if Qdrant
  or a required key is missing in the `rag-secrets` Secret.

If a value in `.env` contains quotes, remove them before creating the Secret
(`--from-env-file` takes values literally).
