"""Generate local credentials once. Never print them to build or CI logs."""

import os
import secrets
from pathlib import Path

path = Path(__file__).resolve().parents[1] / ".env"
try:
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
except FileExistsError:
    print("Сохранён существующий .env")
else:
    with os.fdopen(fd, "w") as file:
        file.write("ADMIN_USER=researcher\n")
        for key in ("ADMIN_PASSWORD", "JWT_SECRET", "POSTGRES_PASSWORD"):
            file.write(f"{key}={secrets.token_hex(32)}\n")
