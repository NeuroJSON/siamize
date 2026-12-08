#!/bin/bash
# perform_pypi_upload=1 when the version of the built packages in dist/ is not on PyPI yet (as jdai, pybj and pyjdata)
PYPKG_BUILD_VERSION=$(awk -F"-" '{ print $2 }' <<< $(ls dist/ | grep -E '^siamize-' | head -1) | sed 's/\.tar\.gz$//')
PYPKG_VERSIONS_STRING=$(pip index versions siamize 2>/dev/null | grep versions:)
PYPKG_VERSIONS_STRING=${PYPKG_VERSIONS_STRING#*:}
UPLOAD_TO_PYPI=1
while IFS=', ' read -ra PYPKG_VERSIONS_ARRAY; do
  for VERSION in "${PYPKG_VERSIONS_ARRAY[@]}"; do
    if [ "$PYPKG_BUILD_VERSION" = "$VERSION" ]; then
      UPLOAD_TO_PYPI=0
    fi
  done;
done <<< "$PYPKG_VERSIONS_STRING"
if [ "$UPLOAD_TO_PYPI" = 1 ]; then
  echo "siamize $PYPKG_BUILD_VERSION wasn't found on PyPI.";
else
  echo "siamize $PYPKG_BUILD_VERSION was found on PyPI.";
fi
echo "perform_pypi_upload=$UPLOAD_TO_PYPI" >> $GITHUB_OUTPUT
