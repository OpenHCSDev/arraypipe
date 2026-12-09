"""The authoring session: datasets, pipelines, compile, run and the events they emit.

An application subclasses :class:`arraypipe.session.session.Session` for its
example pipeline and batch summaries; its clients render the session's state
and call its operations. No client holds session state of its own.
"""
