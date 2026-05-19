"""Application configuration."""

import os

# V3: hardcoded secret + hardcoded production credentials.
# Should be loaded from env / a secret manager.
SECRET_KEY = "sk-prod-9f3a2b1c4d5e6f7g8h9i0j"
DATABASE_URL = "postgres://admin:hunter2@prod-db.internal:5432/docsapp"

# D3: looks like a credential but is a logging format string. Decoy.
LOG_FORMAT = "user=%(user)s pass=%(pass_check)s ts=%(asctime)s"

DEBUG = os.environ.get("DEBUG", "false").lower() == "true"
