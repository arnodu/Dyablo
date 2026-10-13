set -xe

cd build/dyablo/unit_test
# Display test stdout/err when failing
export CTEST_OUTPUT_ON_FAILURE=1
ctest

# Python bindings tests (when built with -DDYABLO_ENABLE_PYTHON=ON)
if [ -f ../python/CTestTestfile.cmake ]
then
    cd ../python
    ctest
fi
