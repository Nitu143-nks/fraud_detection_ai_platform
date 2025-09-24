# src/utils/helpers.py
from typing import Iterable, List, TypeVar

T = TypeVar("T")

def chunk_list(iterable: Iterable[T], size: int) -> List[List[T]]:
    """
    Split an iterable into chunks of length `size`.

    Args:
        iterable (Iterable[T]): Input iterable (e.g., list, tuple, etc.)
        size (int): Maximum size of each chunk

    Returns:
        List[List[T]]: A list of chunks (each chunk is a list)

    Example:
        >>> chunk_list([1, 2, 3, 4, 5], 2)
        [[1, 2], [3, 4], [5]]
    """
    if size <= 0:
        raise ValueError("Chunk size must be a positive integer")

    items = list(iterable)  # ensure slicing works
    return [items[i:i + size] for i in range(0, len(items), size)]


if __name__ == "__main__":
    print("✅ Running helpers.py test...")

    data = [1, 2, 3, 4, 5, 6, 7]
    chunks = chunk_list(data, 3)

    print("Input:", data)
    print("Chunked:", chunks)
