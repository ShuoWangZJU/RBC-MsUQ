#!/bin/bash

set -eu

#samples_dir=../inference_distrib/samples
samples_dir=../inference/samples
surrogate_dir=../surrogate/nn_surrogate/trained_extracted

results_dir=results
results_single_dir=results_single
mkdir -p $results_dir

single_level() {
    #./run_equilibrium.py \
	#$surrogate_dir \
	#$samples_dir/posterior1.single.eq.csv \
	#--output-csv $results_single_dir/forward1.single.eq.csv
	#
    #./run_stretching.py \
	#$surrogate_dir \
	#$samples_dir/posterior1.single.st0.csv \
	#--output-csv $results_single_dir/forward1.single.st0.csv
    #./run_stretching.py \
	#$surrogate_dir \
	#$samples_dir/posterior1.single.st1.csv \
	#--output-csv $results_single_dir/forward1.single.st1.csv
	#
    #./run_relaxation.py \
	#$samples_dir/posterior2.single.re0.csv \
	#--output-csv $results_single_dir/forward2.single.re0.csv
    #./run_relaxation.py \
	#$samples_dir/posterior2.single.re1.csv \
	#--output-csv $results_single_dir/forward2.single.re1.csv
    #./run_relaxation.py \
	#$samples_dir/posterior2.single.re2.csv \
	#--output-csv $results_single_dir/forward2.single.re2.csv
    #./run_relaxation.py \
	#$samples_dir/posterior2.single.re3.csv \
	#--output-csv $results_single_dir/forward2.single.re3.csv
    
	./run_fluctuation.py \
	$samples_dir/posterior2.single.fl.csv \
	--output-csv $results_single_dir/forward2.single.fl.csv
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
