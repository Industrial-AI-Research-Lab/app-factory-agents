import re

SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def is_sha256_hex(value):
    return isinstance(value, str) and SHA256_HEX.fullmatch(value) is not None
