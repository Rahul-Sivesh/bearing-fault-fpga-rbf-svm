:: Re-run both testbenches in the Vivado simulator (Windows). Open "Vivado 2023.x Tcl Shell" or a
:: command prompt where xvlog/xelab/xsim are on the PATH, cd into this sim folder, then run this file.
:: (tv_test_exp.mem and tv_unseen_exp.mem are already included; to regenerate: python ..\tb\make_tb_vectors.py .)
call xvlog ..\rtl\svm_core.v ..\rtl\svm_top.v
call xvlog -sv ..\tb\tb_svm_core.sv ..\tb\tb_svm_top.sv
call xelab tb_svm_core -s core_sim -timescale 1ns/1ps
call xsim core_sim -R -testplusarg Z=tv_test_z.mem -testplusarg EXP=tv_test_exp.mem -testplusarg N=1534
call xsim core_sim -R -testplusarg Z=tv_unseen_z.mem -testplusarg EXP=tv_unseen_exp.mem -testplusarg N=2817
call xelab tb_svm_top -s top_sim -timescale 1ns/1ps
call xsim top_sim -R -testplusarg NS=150
