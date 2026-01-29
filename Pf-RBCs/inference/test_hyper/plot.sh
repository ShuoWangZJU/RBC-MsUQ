#!/bin/bash
results_dir=results_phase_3_thetanew_test_hyper_2
out_dir=kb
underline="_"
suffix=".jpg"

plot()
{
	./plot_profile_likelihood.py $results_dir/$1/latest kb $2
}

for i in 0.05 0.5 5 50
do
	for j in 0.05 0.5 5 50
	do
		for k in 0.05 0.5 5 50
		do
			results_new=$i$underline$j$underline$k
			out_name=$results_new$suffix
			plot $results_new $out_dir/$out_name
		done
	done
done