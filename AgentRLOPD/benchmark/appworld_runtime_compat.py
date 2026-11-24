"""Narrow log-only compatibility for pinned AppWorld 0.1.3.post1.

An invalid model API argument can contain Python Ellipsis. The official call
tracker records it before executing the API, then crashes while saving logs.
Only the JSON log representation is adapted, never API data, DBs or rewards.
"""

from importlib.metadata import version

COMPATIBILITY_ID = "request-log-ellipsis-v1"
ELLIPSIS_LOG_MARKER = {"__agentrl_python_type__": "ellipsis", "repr": "Ellipsis"}


def install():
    if version("appworld") != "0.1.3.post1":
        raise RuntimeError("AppWorld logging compatibility requires pinned 0.1.3.post1")
    import appworld.requester as requester

    if (
        getattr(requester.RequestTracker.save, "agentrl_compatibility", None)
        == COMPATIBILITY_ID
    ):
        return COMPATIBILITY_ID

    def save_request_log(self, file_path):
        records = [
            requester.jsonable_encoder(
                record,
                custom_encoder={
                    type(Ellipsis): lambda value: dict(ELLIPSIS_LOG_MARKER)
                },
            )
            for record in self.requests
        ]
        requester.write_jsonl(records, file_path, silent=True)

    save_request_log.agentrl_compatibility = COMPATIBILITY_ID
    requester.RequestTracker.save = save_request_log
    return COMPATIBILITY_ID
