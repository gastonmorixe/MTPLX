# Fork changes

This branch is a community fork of youssofal/MTPLX, licensed under
Apache-2.0. This file is the notice of modified files that section 4(b) of
the license asks for.

Base: upstream MTPLX v3.1.0 (commit e7d32597).

## Open upstream pull requests merged into this branch

Each one is merged as one unit, so it can be dropped when upstream merges it.

- PR #788: Qwen4 M1/M2 hyper-connection read and attention-split decode
  (MTPLX_R05_ATTN_SPLIT, MTPLX_R09_HC, MTPLX_R10_VERIFY).
- PR #775: Qwen3-Coder XML strict tool grammar and tool_choice=required.
- PR #773: forge fix for the Metal watchdog on external volumes, A_log cast to FP16.
- PR #790: flush the deferred GDN commit before the serial MTP pre-verify snapshot.
- PR #789: keep the native MTP draft for presence and frequency penalties.
- PR #786: route MTP requests with client controls to AR.
- PR #787: honor reasoning_effort "none" and "off" on packs with their own chat_template.jinja.

## Fork-only commits

- README.md: community-fork notice (from commit 8b2bca90).
- research/qwen4-xml-strict-tools: plan and results of the strict tool work (from commit a50346f3).
- mtplx/commands/public.py, tests/test_serve_banner_attribution.py:
  "Powered by MTPLX" line in the serve start banner (from commit ab9afa93).
- docs/qwen4-decode-speed-exp.md: decode experiment guide (from commit a916fc25).
- FORK_CHANGES.md: this file.

## Dropped from the older fork branch

- The earlier qwen4_moe port and its serving guide. v3.1.0 runs qwen4_moe natively.
  Not carried over: MTPLX_QWEN4_FIXED_VERIFY_WIDTHS, the qwen4_family and
  tokenizer_compat helper modules.
- The 2.13.3.1 fork version bump and its CHANGELOG entries.
- The Qwen4-35B-A3B pack build script fix. The script is not in v3.1.0.
- The R05, R09, R10, strict tool and thread-group cap commits. They are covered
  by PR #788, PR #775 and the upstream fix for issue #758.

## Not yet carried over

- Strict tool-call startup check and pretty request logs (server/log_render.py),
  and the log polish that follows it. They need a manual merge with v3.1.0
  server code and a test run first.

## Reporting problems

Report problems with this fork in the fork repository, not upstream.
