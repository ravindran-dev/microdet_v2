"""Exception types. Each carries the CLI exit code it maps to."""


class MicroDetError(Exception):
    exit_code = 4


class ConfigError(MicroDetError):
    exit_code = 2


class MissingInputError(MicroDetError):
    exit_code = 3


class ValidationFailure(MicroDetError):
    exit_code = 5
