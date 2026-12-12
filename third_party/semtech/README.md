# Semtech LR-FHSS MAC driver (external code)

`lr_fhss_mac.c` is copied unmodified from Semtech's SX126x driver,
https://github.com/Lora-net/sx126x_driver (v2.5.0), under the Clear BSD License reproduced in the
file header. Copyright Semtech Corporation 2021.

It is not compiled or linked. We include it so the Python ports can be checked against it: the hop-sequence generator
`sim/lrfhss_sim.py:build_driver_sequences` and the payload coding chain in `sim/lrfhss_fec.py`
(`lr_fhss_get_hop_params` and the Galois LFSR in `lr_fhss_process_parameters`).
