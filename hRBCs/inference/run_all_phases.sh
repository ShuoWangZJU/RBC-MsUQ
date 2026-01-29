#!/bin/bash

set -eu

nsamples=10000
st_data_dir=./exp_data
relax_data_dir=./exp_data
fluc_data_dir=./exp_data
surrogate_dir=../surrogate/nn_surrogate/trained_extracted
cores=11

phase_1_1_dir=results_phase_1_1
phase_1_2_dir=results_phase_1_2
phase_1_3_dir=results_phase_1_3
phase_2_1_dir=results_phase_2_1
phase_2_2_dir=results_phase_2_2
phase_2_3_dir=results_phase_2_3
phase_3_dir=results_phase_3

phase_1_1() {
    mpirun -n $cores ./run_phase_1_1.py \
	$surrogate_dir \
	--nsamples $nsamples \
	--cores $cores \
	--stretch-exp $st_data_dir/mills_2004/mills_2004_divided_D.csv $st_data_dir/suresh_2005/suresh_2005_divided_D.csv \
	--output-dir $phase_1_1_dir
}

phase_1_2() {
    mpirun -n $cores ./run_phase_1_2.py \
	$phase_1_1_dir \
	--nsamples $nsamples \
	--cores $cores \
	--output-dir $phase_1_2_dir
}

phase_1_3() {
    mpirun -n $cores ./run_phase_1_3.py \
	$phase_1_2_dir \
	--nsamples $nsamples \
	--cores $cores \
	--output-dir $phase_1_3_dir
}

phase_2_1() {
    mpirun -n $cores ./run_phase_2_1.py \
	$surrogate_dir \
	$phase_1_2_dir \
	--nsamples $nsamples \
	--cores $cores \
	--relax-exp $relax_data_dir/hochmut_1979/*.csv \
	--fluc-exp $fluc_data_dir/suresh_2008/suresh_2008.csv \
	--output-dir $phase_2_1_dir
}

phase_2_2() {
    mpirun -n $cores ./run_phase_2_2.py \
	$phase_2_1_dir \
	--nsamples $nsamples \
	--cores $cores \
	--output-dir $phase_2_2_dir
}

phase_2_3() {
    mpirun -n $cores ./run_phase_2_3.py \
	$phase_2_2_dir \
	--nsamples $nsamples \
	--cores $cores \
	--output-dir $phase_2_3_dir
}

phase_3() {
    mpirun -n $cores ./run_phase_3.py \
	$surrogate_dir \
	$phase_1_1_dir \
	$phase_1_2_dir \
	$phase_2_1_dir \
	$phase_2_2_dir \
	--nsamples $nsamples \
	--cores $cores \
	--stretch-exp $st_data_dir/mills_2004/mills_2004.csv $st_data_dir/suresh_2005/suresh_2005.csv \
	--relax-exp $relax_data_dir/hochmut_1979/*.csv \
	--fluc-exp $fluc_data_dir/suresh_2008/suresh_2008.csv \
	--output-dir $phase_3_dir
}

collect_samples() {
    samples_dir=samples
    mkdir -p samples

    #./korali_to_csv.py $phase_1_1_dir/equilibrium/latest $samples_dir/posterior1.single.eq.csv
    #./korali_to_csv.py $phase_1_1_dir/stretch_0/latest $samples_dir/posterior1.single.st0.csv
    #./korali_to_csv.py $phase_1_1_dir/stretch_1/latest $samples_dir/posterior1.single.st1.csv
	
    #./korali_to_csv.py $phase_1_2_dir/latest $samples_dir/posterior1.hyperparams.csv
	
    #./korali_to_csv.py $phase_1_3_dir/latest $samples_dir/posterior1.thetanew.csv
	#
    #./korali_to_csv.py $phase_2_1_dir/relax_0/latest $samples_dir/posterior2.single.re0.csv
    #./korali_to_csv.py $phase_2_1_dir/relax_1/latest $samples_dir/posterior2.single.re1.csv
    #./korali_to_csv.py $phase_2_1_dir/relax_2/latest $samples_dir/posterior2.single.re2.csv
    #./korali_to_csv.py $phase_2_1_dir/relax_3/latest $samples_dir/posterior2.single.re3.csv
	#./korali_to_csv.py $phase_2_1_dir/fluctuation/latest $samples_dir/posterior2.single.fl.csv
	#
    ./korali_to_csv.py $phase_2_2_dir/latest $samples_dir/posterior2.hyperparams.csv
	#
    ./korali_to_csv.py $phase_2_3_dir/latest $samples_dir/posterior2.thetanew.csv
	#
    #./korali_to_csv.py $phase_3_dir/equilibrium/latest $samples_dir/posterior3.hierarchical.eq.csv
    #./korali_to_csv.py $phase_3_dir/stretch_0/latest $samples_dir/posterior3.hierarchical.st0.csv
    #./korali_to_csv.py $phase_3_dir/stretch_1/latest $samples_dir/posterior3.hierarchical.st1.csv
    #./korali_to_csv.py $phase_3_dir/relax_0/latest $samples_dir/posterior3.hierarchical.re0.csv
    #./korali_to_csv.py $phase_3_dir/relax_1/latest $samples_dir/posterior3.hierarchical.re1.csv
    #./korali_to_csv.py $phase_3_dir/relax_2/latest $samples_dir/posterior3.hierarchical.re2.csv
    #./korali_to_csv.py $phase_3_dir/relax_3/latest $samples_dir/posterior3.hierarchical.re3.csv
    #./korali_to_csv.py $phase_3_dir/fluctuation/latest $samples_dir/posterior3.hierarchical.fl.csv
}

#phase_1_1
#phase_1_2
#phase_1_3
#phase_2_1
phase_2_2
phase_2_3
#phase_3

collect_samples
