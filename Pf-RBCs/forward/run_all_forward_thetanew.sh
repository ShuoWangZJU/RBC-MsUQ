#!/bin/bash

set -eu

samples_dir=../inference/samples
surrogate_dir=../surrogate/nn_surrogate/trained_extracted

results_dir=results
results_dir_thetanew=results_thetanew
mkdir -p $results_dir

single_level() {
    ./run_equilibrium.py \
	$surrogate_dir \
	$samples_dir/posterior.single.eq.csv \
	--output-csv $results_dir/forward.single.eq.csv

    ./run_stretching.py \
	$surrogate_dir \
	$samples_dir/posterior.single.st0.csv \
	--output-csv $results_dir/forward.single.st0.csv
    ./run_stretching.py \
	$surrogate_dir \
	$samples_dir/posterior.single.st1.csv \
	--output-csv $results_dir/forward.single.st1.csv

    ./run_relaxation.py \
	$samples_dir/posterior.single.re0.csv \
	--output-csv $results_dir/forward.single.re0.csv
    ./run_relaxation.py \
	$samples_dir/posterior.single.re1.csv \
	--output-csv $results_dir/forward.single.re1.csv
    ./run_relaxation.py \
	$samples_dir/posterior.single.re2.csv \
	--output-csv $results_dir/forward.single.re2.csv
    ./run_relaxation.py \
	$samples_dir/posterior.single.re3.csv \
	--output-csv $results_dir/forward.single.re3.csv
    
	./run_fluctuation.py \
	$surrogate_dir \
	$samples_dir/posterior.single.fl.csv \
	--output-csv $results_dir/forward.single.fl.csv
}

hierarchical() {
    ./run_equilibrium.py \
	$surrogate_dir \
	$samples_dir/posterior.hierarchical.eq.csv \
	--output-csv $results_dir/forward.hierarchical.eq.csv

    ./run_stretching.py \
	$surrogate_dir \
	$samples_dir/posterior.hierarchical.st0.csv \
	--output-csv $results_dir/forward.hierarchical.st0.csv
    ./run_stretching.py \
	$surrogate_dir \
	$samples_dir/posterior.hierarchical.st1.csv \
	--output-csv $results_dir/forward.hierarchical.st1.csv

    ./run_relaxation.py \
	$samples_dir/posterior.hierarchical.re0.csv \
	--output-csv $results_dir/forward.hierarchical.re0.csv
    ./run_relaxation.py \
	$samples_dir/posterior.hierarchical.re1.csv \
	--output-csv $results_dir/forward.hierarchical.re1.csv
    ./run_relaxation.py \
	$samples_dir/posterior.hierarchical.re2.csv \
	--output-csv $results_dir/forward.hierarchical.re2.csv
    ./run_relaxation.py \
	$samples_dir/posterior.hierarchical.re3.csv \
	--output-csv $results_dir/forward.hierarchical.re3.csv
    
	./run_fluctuation.py \
	$surrogate_dir \
	$samples_dir/posterior.hierarchical.fl.csv \
	--output-csv $results_dir/forward.hierarchical.fl.csv
}

hierarchical_thetanew() {
    #./run_equilibrium.py \
	#$surrogate_dir \
	#$samples_dir/posterior1.thetanew.csv \
	#--output-csv $results_dir_thetanew/forward1.hierarchical.eq.csv
	#
    #./run_stretching.py \
	#$surrogate_dir \
	#$samples_dir/posterior1.thetanew.csv \
	#--output-csv $results_dir_thetanew/forward1.hierarchical.st.csv

    ./run_relaxation.py \
	$surrogate_dir \
	$samples_dir/posterior2.thetanew.csv \
	--output-csv $results_dir_thetanew/forward2.hierarchical.re.csv
    
	./run_fluctuation.py \
	$samples_dir/posterior2.thetanew.csv \
	--output-csv $results_dir_thetanew/forward2.hierarchical.fl.csv
}

##hierarchical
hierarchical_thetanew
