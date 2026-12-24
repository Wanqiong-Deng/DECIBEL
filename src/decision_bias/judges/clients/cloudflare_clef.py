import os
import re

from decision_bias.judges.clients.http_transport import DecisionHTTPClient


class ClefClient(DecisionHTTPClient):
    def endpoint(self):
        account = os.environ.get(self.profile.account_id_env or "", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", account):
            raise ValueError("Cloudflare account ID is missing or invalid")
        return (
            self.profile.base_url.rstrip("/")
            + "/accounts/"
            + account
            + "/ai/run/"
            + self.profile.model_id
        )
