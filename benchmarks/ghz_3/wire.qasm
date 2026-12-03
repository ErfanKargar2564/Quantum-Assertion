OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
u(pi/2,0,pi) q[2];
cx q[1],q[2];
cx q[1],q[0];