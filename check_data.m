clc, clear 

load("forward_identification_without_raw_data.mat");

u_fwd = u_train;

load("inverse_identification_without_raw_data.mat");

y_fwd = y_train;

compare = u_fwd == y_train