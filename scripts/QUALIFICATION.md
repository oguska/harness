# Optional container fixtures

Gitea CI runs native Linux checks without provisioning containers. To run
container integration tests locally, use a local Docker daemon with a Unix
socket. Pull `alpine:3.22` and `debian:bookworm-slim`, resolve their image IDs
with `docker image inspect`, and pass them to `prepare_container_fixtures.py`
as `--image` and `--bash-image` respectively.

prepare_container_fixtures.py accepts only loaded immutable IDs, checks Linux and
matching image architectures, then creates a minimal implicit-volume negative
fixture by creating (never starting) a network-disabled container and committing
its VOLUME metadata. This avoids build-engine differences and registry lookups.
The temporary container is removed in a finally block. It uses a private Docker configuration
and explicit socket. The generated fixtures.env is suitable for GITHUB_ENV; it
contains image IDs and a local socket path, never provider credentials.

The helper retains images for the caller's test run and does not prune shared
Docker state. Native test cases own and remove their individual containers.
