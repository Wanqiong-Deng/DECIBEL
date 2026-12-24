from decision_bias.judges.clients.http_transport import DecisionHTTPClient


class OpenAIDecisionsClient(DecisionHTTPClient):
    def endpoint(self):
        return self.profile.base_url.rstrip("/") + "/v1/decisions"
