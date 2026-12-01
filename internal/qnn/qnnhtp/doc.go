// Package qnnhtp is QAIRT's QnnHtp.dll (2.52.0.261104) translated by Bao
// (github.com/moriyoshi/bao) into Go: the DLL's image is linked into the binary and loaded from
// memory, so the Hexagon NPU runs with only the drivers Windows on Arm ships. internal/qnn links it
// on windows/arm64 unless built with the tag noqnnbao; elsewhere the package is empty.
//
// It is internal so that only BonsaiAI's own programs incorporate it: QnnHtp.dll is under
// Qualcomm's AI Stack License (LICENSE-QUALCOMM.pdf), which allows its object code only as part
// of an application. gen.sh regenerates the package; README.md tells how and what each file is.
// Everything here but doc.go, gen.sh and the READMEs is generated: do not edit it.
package qnnhtp
