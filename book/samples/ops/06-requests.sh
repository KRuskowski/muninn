curl -sS localhost:7700/metrics | grep -E '^muninn_http_requests_total\{method="POST",route="/v1/backup"'
