#!/bin/bash
# Check that the python hydro main (core/python/examples/dyablo_hydro.py) gives
# the same results as the C++ hydro main (dyablo --main=hydro) :
# identical scalar_data log lines and identical last.ini
#
# Usage (from repository root, after building with -DDYABLO_ENABLE_PYTHON=ON) :
#   .gitlab-ci/run_python_acceptance.sh <output directory>

set -x

if [ $# -lt 1 ]
then
    echo "run_python_acceptance.sh <output directory>"
    exit -1
fi

root=`pwd`
out=$root/$1
nmpi=2

# test_blast_2D_block.ini, modified so that the mesh changes often
# (sections are re-opened at the end of the file : last value wins)
for dir in cpp py
do
    mkdir -p $out/$dir
    cat $root/build/dyablo/bin/test_blast_2D_block.ini > $out/$dir/test.ini
    cat >> $out/$dir/test.ini << EOF

[run]
nstepmax=60
enable_output=false
enable_checkpoint=false

[amr]
cycle_frequency=1
load_balancing_frequency=5
EOF
done

cd $out/cpp
OMP_NUM_THREADS=2 mpirun -np $nmpi $root/build/dyablo/bin/dyablo --main=hydro test.ini > cpp.log 2>&1 || exit 1

cd $out/py
OMP_NUM_THREADS=2 PYTHONPATH=$root/build/dyablo/python mpirun -np $nmpi python3 $root/core/python/examples/dyablo_hydro.py test.ini > py.log 2>&1 || exit 1

cd $out
nlines=`grep -c '^scalar_data' cpp/cpp.log`
if [ $nlines -eq 0 ]
then
    echo "No scalar_data in C++ log"
    exit 1
fi
diff <(grep '^scalar_data' cpp/cpp.log) <(grep '^scalar_data' py/py.log) || exit 1
diff cpp/last.ini py/last.ini || exit 1

echo "Python and C++ hydro mains match (${nlines} scalar_data lines)"
