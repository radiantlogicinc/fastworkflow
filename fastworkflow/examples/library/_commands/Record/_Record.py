import fastworkflow


class Context:
    """Record is a base of Book and Member: the commands every record has. No object is a
    plain Record, so the workflow never stands on one."""

    occupiable = False

    @classmethod
    def get_state(cls, record):
        """Never called for a live object, because none is a plain Record. Not needed: the startup
        check already skips a context declared occupiable = False. Kept to show the EPHEMERAL spelling."""
        return fastworkflow.EPHEMERAL
