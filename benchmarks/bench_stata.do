clear all
set more off
assert c(SE)==1
import delimited "panel.csv", clear asdouble
timer clear
timer on 1
mixed y || day:, reml nolog
timer off 1
assert e(converged)
assert e(N)==_N
timer list 1
scalar ms = 1000*r(t1)
matrix b = e(b)
file open out using "result.txt", write replace
file write out %24.17g (ms) " " %24.17g (b[1,1]) " " %24.17g (exp(2*b[1,2])) " " %24.17g (exp(2*b[1,3])) " " %24.17g (e(ll)/e(N)) _n
file write out "StataNow `c(stata_version)' SE `c(born_date)'" _n
file close out
