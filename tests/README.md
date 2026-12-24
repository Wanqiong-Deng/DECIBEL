# Test organization

Tests are grouped by configuration, datasets, judgments, providers, experiments,
biases, runtime, CLI, and compatibility. Commands and current paths are documented
in the [command guide](../docs/RUNBOOK.md).

The root conftest disables network access for every test directory. Shared builders,
fake clients, and resource helpers live in support; tests do not import other tests
or patch sys.path. Production code does not import tests.

Tests mirror src/: tests/bias/<bias>/, tests/design/, tests/judges/, tests/generation/, tests/collection/, tests/analysis/.
Bias tests cover bandwagon, authority, source_preference, and identity_fairness.
The two module-1 factors are tested within the combined presentation experiment.

fixtures/native_contracts holds native-interface contracts and pinned development
source excerpts. Other synthetic inputs are built by explicit fixture functions in
tests/support (clients.py, runtime.py, identity.py, assigned_protocol.py,
selected_protocol.py); they are not actual generation or human review.

A test requiring the unreleased historical pilot archive is skipped when that
local archive is unavailable. Passing offline tests does not establish live
service access, research acceptance, or formal data eligibility.

The `results/` tests check collector timing/version segments, immutable exports,
raw remapping across all existing run families, partial/failure histories, pointers,
credential isolation, symlink/path rejection, tampering beyond checksums, and
separate fairness/origin tables.
The legacy multi-attempt fixture explicitly omits modern collector evidence;
new collector-corruption tests cover rejection of edited recorded raw segments.
