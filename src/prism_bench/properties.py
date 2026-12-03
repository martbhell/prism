# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The POSIX properties PRISM judges, in a module that the record, the plan, and
the site profile can each import."""

from typing import Literal

Property = Literal[
    "close_to_open",
    "rename_exclusive",
    "fcntl_exclusion",
    "flock_exclusion",
    "excl_create",
    "atomic_replace",
    "no_estale",
    "append_atomic",
    "visible_within_timeout",
    "inplace_atomic",
    "link_exclusive",
    "write_visible",
]
"""The POSIX properties the `coord.*` and `swarm.*` scenarios check, defined in
docs/posix-semantics.md."""
