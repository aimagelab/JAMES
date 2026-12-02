# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Vendored core of the Jacobian lens reference implementation (``jlens``,
Apache-2.0, see LICENSE in this directory): the estimator (``fitting``), the
lens container (``lens``) and the HuggingFace wrapper (``hf``). Imports were
made relative; the code is otherwise unchanged. See NOTICE at the repository root."""
from .lens import JacobianLens

__all__ = ["JacobianLens"]
