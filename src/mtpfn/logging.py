from functools import lru_cache


@lru_cache(maxsize=None)
def print_once(message):
    print(message)
