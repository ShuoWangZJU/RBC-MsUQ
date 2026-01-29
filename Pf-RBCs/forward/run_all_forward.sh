#!/bin/bash

set -eu

#samples_dir=../inference_test_eqst/samples
samples_dir=../inference/samples
surrogate_dir=../surrogate/nn_surrogate/trained_extracted

results_dir=results
results_dir_single=results_single
mkdir -p $results_dir
mkdir -p $results_dir_single

single_level() {
    ./run_fluctuation.py \
	$surrogate_dir \
	$samples_dir/posterior.single.fl.csv \
	--output-csv $results_dir_single/forward.single.fl.csv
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

single_level
#hierarchical
