#!/usr/bin/env bash
# The version a release.yml build is for, and the release feed its packages
# check for updates. Writes `version=` and `releases_api=` to $GITHUB_OUTPUT.
#
#   tag push v0.8.0               -> 0.8.0
#   dispatch with release_tag     -> that tag without the v (RELEASE_TAG_INPUT)
#   anything else                 -> git describe (0.7.0-3-gabc1234)
set -euo pipefail
if [[ "${GITHUB_REF:-}" == refs/tags/* ]]; then
  VERSION="${GITHUB_REF#refs/tags/}"
elif [[ -n "${RELEASE_TAG_INPUT:-}" ]]; then
  VERSION="${RELEASE_TAG_INPUT}"
else
  VERSION="$(git describe --tags --always --dirty)"
fi
VERSION="${VERSION#v}"
RELEASES_API="${GITHUB_API_URL:-https://api.github.com}/repos/${GITHUB_REPOSITORY:-barium56/ld-decode-rust}/releases"
echo "version=${VERSION}" >> "${GITHUB_OUTPUT:-/dev/stdout}"
echo "releases_api=${RELEASES_API}" >> "${GITHUB_OUTPUT:-/dev/stdout}"
echo "Building version ${VERSION}; packages check ${RELEASES_API}"
