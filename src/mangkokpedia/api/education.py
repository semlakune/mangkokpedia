"""Education_Service — per-style educational record lookup.

The service holds a fully-populated, taxonomy-ordered view of every
canonical ``Mie_Ayam_Style`` record. Records are produced by merging a
:class:`mangkokpedia.data.codec.Taxonomy` with a
:class:`mangkokpedia.data.codec.DescriptionDocument` via
:func:`mangkokpedia.data.codec.merge`, which is the single seam between
the on-disk JSON shape and the in-memory record.

``EducationRecord`` is defined in :mod:`mangkokpedia.data.codec` to
avoid an import cycle with the api layer; this module re-exports it so
callers can import it from ``mangkokpedia.api.education`` regardless of
where the dataclass is declared.

Wiring from codec output
------------------------
The recommended construction path is::

    from mangkokpedia.data.codec import merge, parse_descriptions, parse_taxonomy
    from mangkokpedia.api.education import EducationService

    taxonomy = parse_taxonomy(taxonomy_path)
    descriptions = parse_descriptions(descriptions_path)
    education = EducationService(merge(taxonomy, descriptions))

The convenience factory :func:`services_from_codec` performs the same
sequence and additionally constructs the paired
:class:`mangkokpedia.api.atlas.AtlasService`; see its docstring for
details.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from mangkokpedia.data.codec import (
    CANONICAL_STYLES,
    EducationRecord,
    merge,
    parse_descriptions,
    parse_taxonomy,
)

if TYPE_CHECKING:
    from mangkokpedia.api.atlas import AtlasService


__all__ = [
    "EducationRecord",
    "EducationService",
    "UnknownStyleError",
    "services_from_codec",
]


class UnknownStyleError(KeyError):
    """Raised by :meth:`EducationService.get` for any style identifier
    that is not one of the canonical eight.

    Subclasses :class:`KeyError` so callers may treat it as a missing
    key. The route handler maps this to HTTP 404 (Requirement 5.4).
    """

    def __init__(self, style: str) -> None:
        super().__init__(style)
        self.style: str = style

    def __str__(self) -> str:  # pragma: no cover - debug aid only
        return f"unknown style: {self.style!r}"


class EducationService:
    """In-memory lookup over the eight canonical educational records.

    Parameters
    ----------
    records:
        An iterable of :class:`EducationRecord` instances. The service
        stores them in a dict keyed by ``record.style``. Records are
        not required to arrive in canonical order; :meth:`all` always
        returns them in :data:`CANONICAL_STYLES` order regardless of
        construction order.

    Notes
    -----
    The service performs no I/O after construction. Callers are
    expected to supply a fully populated record set produced by
    :func:`mangkokpedia.data.codec.merge`; validation of the per-record
    field shapes (non-empty strings, ``key_features`` length bounds,
    Bahasa Indonesia content) is the codec's responsibility.
    """

    __slots__ = ("_records",)

    def __init__(self, records: Iterable[EducationRecord]) -> None:
        self._records: dict[str, EducationRecord] = {
            record.style: record for record in records
        }

    def get(self, style: str) -> EducationRecord:
        """Return the educational record for ``style``.

        Raises
        ------
        UnknownStyleError
            If ``style`` is not a key in this service's record map.
        """

        try:
            return self._records[style]
        except KeyError:
            raise UnknownStyleError(style) from None

    def all(self) -> tuple[EducationRecord, ...]:
        """Return all stored records in :data:`CANONICAL_STYLES` order.

        Styles missing from the underlying record map are silently
        omitted; in normal operation the service is constructed from
        :func:`merge` output, which is keyed on every canonical style.
        """

        return tuple(
            self._records[style]
            for style in CANONICAL_STYLES
            if style in self._records
        )


def services_from_codec(
    taxonomy_path: Path, descriptions_path: Path
) -> tuple["EducationService", "AtlasService"]:
    """Build the paired ``EducationService`` + ``AtlasService`` from
    on-disk codec inputs.

    This is a thin convenience wrapper around the recommended wiring
    path documented at the module level. Imports
    :class:`mangkokpedia.api.atlas.AtlasService` lazily to avoid a
    circular import (the atlas module imports
    ``EducationService`` from this module).
    """

    from mangkokpedia.api.atlas import AtlasService

    taxonomy = parse_taxonomy(taxonomy_path)
    descriptions = parse_descriptions(descriptions_path)
    education = EducationService(merge(taxonomy, descriptions))
    atlas = AtlasService(education)
    return education, atlas
