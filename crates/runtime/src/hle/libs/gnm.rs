//! libSceGnmDriver, the console's graphics driver: what the game still asks of it. The port draws at the engine's own graphics layer
//! (`native`), so nothing of this leads anywhere. Left are a few answers its start waits for, and the draws of batches, which the engine
//! writes past its layer: those are recorded where it asks for them.
//!
//! (Seen asked for with `calls.txt`, 2026-12-24: the first nine below. The others are imported by the program and answered with nothing.)

use crate::hle::Registry;
use crate::{reg, sysv};

/// Words a list begins with on the console; the engine goes on after them.
const BEGINNING: u32 = 0x100;

/// Fills a place in a list that nobody reads: empty commands, so that it looks like one.
unsafe fn empty(at: *mut u32, n: u32) -> u32 {
    if at.is_null() {
        return 0;
    }
    // SAFETY: the engine's room for these words.
    unsafe {
        for i in 0..n as usize {
            at.add(i).write(0x8000_0000);
        }
    }
    n
}

sysv! {
    fn sceGnmDrawInitDefaultHardwareState350(cmd: *mut u32, n: u32) -> u32 { empty(cmd, n.min(BEGINNING)) }
    fn sceGnmDispatchInitDefaultHardwareState(cmd: *mut u32, n: u32) -> u32 { empty(cmd, n.min(BEGINNING)) }
    fn sceGnmInsertWaitFlipDone(cmd: *mut u32, n: u32, handle: i32, index: i32) -> i32 { empty(cmd, n); 0 }
    fn sceGnmMapComputeQueue(pipe: u32, queue: u32, base: u64, size: u32, read: u64) -> i32 { 1 }
    fn sceGnmMapComputeQueueWithPriority(pipe: u32, queue: u32, base: u64, size: u32, read: u64, priority: u32) -> i32 { 1 }
    /// An address nobody reads from.
    fn sceGnmGetTheTessellationFactorRingBufferBaseAddress() -> u64 { 0xFF_0000_0000 }
    fn sceGnmAreSubmitsAllowed() -> i32 { 1 }
    fn sceGnmSubmitDone() -> i32 { 0 }
    fn sceGnmAddEqEvent(eq: u64, id: u64, udata: u64) -> i32 {
        if let Some(q) = crate::hle::kernel::equeue::from_handle(eq) {
            q.add(id, crate::hle::kernel::equeue::EVFILT_GRAPHICS, 0, 0);
        }
        0
    }
    fn sceGnmDeleteEqEvent(eq: u64, id: u64) -> i32 {
        if let Some(q) = crate::hle::kernel::equeue::from_handle(eq) {
            q.remove(id, crate::hle::kernel::equeue::EVFILT_GRAPHICS);
        }
        0
    }

    // A batch's draws: how many corners; the instances stand in the engine's context.
    fn sceGnmDrawIndexAuto(cmd: *mut u32, n: u32, count: u32, flags: u32) -> i32 {
        crate::native::layer::emitted(count);
        empty(cmd, n);
        0
    }
    fn sceGnmDispatchDirect(cmd: *mut u32, n: u32, x: u32, y: u32, z: u32, flags: u32) -> i32 {
        crate::native::layer::emitted_dispatch();
        empty(cmd, n);
        0
    }
}

/// Commands and questions nothing comes of: each says once that it was asked for.
macro_rules! nothing {
    ($r:expr, [$($name:ident),* $(,)?]) => {{
        sysv! {
            $(fn $name() -> i32 {
                static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    crate::warn!("{} asked for, though nothing draws that way: {:x?}", stringify!($name), crate::native::patch::callers(8));
                }
                0
            })*
        }
        reg!($r, "libSceGnmDriver", [$($name),*]);
    }};
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceGnmDriver", [
        sceGnmDrawInitDefaultHardwareState350, sceGnmDispatchInitDefaultHardwareState, sceGnmInsertWaitFlipDone, sceGnmMapComputeQueue,
        sceGnmMapComputeQueueWithPriority, sceGnmGetTheTessellationFactorRingBufferBaseAddress, sceGnmAreSubmitsAllowed, sceGnmSubmitDone,
        sceGnmAddEqEvent, sceGnmDeleteEqEvent, sceGnmDrawIndexAuto, sceGnmDispatchDirect,
    ]);
    nothing!(r, [
        sceGnmDrawInitDefaultHardwareState200, sceGnmDrawInitToDefaultContextState400, sceGnmSetVsShader, sceGnmUpdateVsShader, sceGnmSetPsShader,
        sceGnmUpdatePsShader, sceGnmSetPsShader350, sceGnmUpdatePsShader350, sceGnmSetCsShader, sceGnmSetCsShaderWithModifier, sceGnmSetEsShader,
        sceGnmSetLsShader, sceGnmSetHsShader, sceGnmUpdateHsShader, sceGnmSetGsShader, sceGnmUpdateGsShader, sceGnmSetEmbeddedVsShader,
        sceGnmSetEmbeddedPsShader, sceGnmSetVgtControl, sceGnmResetVgtControl, sceGnmInsertPushMarker, sceGnmInsertPushColorMarker,
        sceGnmInsertPopMarker, sceGnmInsertSetMarker, sceGnmInsertSetColorMarker, sceGnmInsertDingDongMarker, sceGnmInsertThreadTraceMarker,
        sceGnmSubmitCommandBuffers, sceGnmSubmitAndFlipCommandBuffers, sceGnmSubmitCommandBuffersForWorkload,
        sceGnmSubmitAndFlipCommandBuffersForWorkload, sceGnmCreateWorkloadStream, sceGnmDestroyWorkloadStream, sceGnmBeginWorkload,
        sceGnmEndWorkload, sceGnmDingDong, sceGnmDingDongForWorkload, sceGnmGetEqEventType, sceGnmGetEqTimeStamp, sceGnmDrawIndex,
        sceGnmDrawIndexOffset, sceGnmDrawIndexIndirect, sceGnmDrawIndirect, sceGnmDrawIndexIndirectCountMulti, sceGnmDispatchIndirect,
        sceGnmDispatchIndirectOnMec, sceGnmComputeWaitOnAddress, sceGnmComputeWaitSemaphore, sceGnmUnmapComputeQueue,
        sceGnmLogicalCuMaskToPhysicalCuMask, sceGnmLogicalCuIndexToPhysicalCuIndex, sceGnmGetOffChipTessellationBufferSize, sceGnmFlushGarlic,
        sceGnmValidateCommandBuffers, sceGnmDebugHardwareStatus, sceGnmSetupMipStatsReport, sceGnmDisableMipStatsReport,
        sceGnmRequestMipStatsReportAndReset, sceGnmSetGsRingSizes, sceGnmIsUserPaEnabled, sceGnmDriverCaptureInProgress,
        sceGnmDriverTriggerCapture, sceGnmDriverTraceInProgress, sceGnmGetGpuBlockStatus, sceGnmGetGpuInfoStatus, sceGnmGetLastWaitedAddress,
        sceGnmGetNumTcaUnits, sceGnmLogicalTcaUnitToPhysical, sceGnmGetProtectionFaultTimeStamp, sceGnmGetShaderProgramBaseAddress,
        sceGnmGetShaderStatus, sceGnmSetWaveLimitMultipliers, sceGnmFindResourcesPublic, sceGnmGetOwnerName,
        sceGnmGetPhysicalCounterFromVirtualized, sceGnmGetResourceBaseAddressAndSizeInBytes, sceGnmGetResourceName, sceGnmGetResourceShaderGuid,
        sceGnmGetResourceType, sceGnmGetResourceUserData, sceGnmQueryResourceRegistrationUserMemoryRequirements, sceGnmRegisterGdsResource,
        sceGnmRegisterOwner, sceGnmRegisterResource, sceGnmSetResourceRegistrationUserMemory, sceGnmSetResourceUserData,
        sceGnmUnregisterAllResourcesForOwner, sceGnmUnregisterOwnerAndResources, sceGnmUnregisterResource, sceRazorIsLoaded,
        sceRazorCaptureImmediate, sceRazorCaptureCommandBuffersOnlyImmediate, sceRazorCaptureSinceLastFlip,
        sceRazorCaptureCommandBuffersOnlySinceLastFlip,
    ]);
}
