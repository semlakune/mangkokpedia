"""Provider implementations untuk dataset builder.

Setiap provider mengekspos ``search(query, limit)`` yang mengembalikan
``Iterator[ProviderItem]``. Builder ortogonal dari fetch bytes ke disk:
provider hanya menyediakan metadata + download URL.
"""

from .base import Provider, ProviderItem, ProviderUnavailable

__all__ = ("Provider", "ProviderItem", "ProviderUnavailable")
