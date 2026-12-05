class ConfigError(Exception):
    """
    The project's model configuration is unsafe or inconsistent, e.g. an
    alias with more than one model (fallback) or an alias with no role.

    Raised at load time, before any API call, so a bad config can never
    produce results.
    """


class RejectedResponse(Exception):
    """
    A model answered, but not the model that was asked for (a fallback,
    or the provider reported a different model). The answer is not used
    and not cached: it would record the wrong author or the wrong judge.
    """
