"""Domain errors for conversation operations."""


class ConversationNotFoundError(LookupError):
    """The requested conversation does not exist in this store."""


class ConversationClosedError(ValueError):
    """A message cannot be appended to a closed conversation."""


class ConversationAccessDeniedError(PermissionError):
    """The caller is not authorized to access the requested conversation."""
