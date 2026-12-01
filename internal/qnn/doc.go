// Package qnn binds the Qualcomm AI Engine Direct (QNN) C API with purego.
//
// BonsaiAI loads only QnnHtp.dll, the front end of the HTP (Hexagon NPU) backend. With no
// QnnHtpV*Stub.dll beside it, QnnHtp.dll switches to the Hexagon NPU Runtime Driver (HNRD) that
// the Snapdragon NPU driver installs (the driver's HTP folder: HtpUsrDrv.dll, the prepare library,
// the signed skel), so a machine needs nothing beyond its stock drivers. See QAIRT's
// "Hexagon NPU Runtime Driver (Windows Only)" and docs/design/architecture.md.
//
// The struct layouts follow the QAIRT 2.52 headers (include/QNN/QnnTypes.h, QnnInterface.h). The
// package builds only on arm64: QnnGraph_addNode takes Qnn_OpConfig_t by value, and AAPCS64 (which
// Windows on Arm follows for fixed arguments) passes a composite larger than 16 bytes as a pointer to
// a caller-owned copy, which is how GraphAddNode calls it.
package qnn
