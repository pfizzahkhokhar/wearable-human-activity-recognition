"""load database settings with environment overrides"""

import os


_DEFAULT_DATABASE_URL = ""


# prefer the configured database connection when available
def database_url():
    return os.environ.get("IAB330_DATABASE_URL", _DEFAULT_DATABASE_URL)
