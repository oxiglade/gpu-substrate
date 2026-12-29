#![cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
mod common;
use common::*;
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use gpu_substrate::{View, cuda::*};
use std::{ffi::CString, ptr, sync::Arc};

const SOURCE: &str = r#"
extern "C" __global__ void broadcast(const float *x, float *y, unsigned w, unsigned n) {
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n) y[i]=x[i]+x[i%w];
}
extern "C" __global__ void consume(const float *x, float *y, unsigned n) {
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n) y[i]=2*x[i];
}
extern "C" __global__ void step(unsigned *x, const unsigned *extra, unsigned n) {
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n) x[i]=x[i]*2+(extra ? extra[i] : 1);
}"#;

fn compile() -> CString {
    let ptx = compile_ptx_with_opts(
        SOURCE,
        CompileOptions {
            fmad: Some(false),
            arch: Some("compute_61"),
            ..Default::default()
        },
    );
    CString::new(ptx.unwrap().to_src()).unwrap()
}

fn module(ctx: &Arc<Context>) -> Arc<Module> {
    let ptx = std::env::var_os("REBIND_PTX").map_or_else(compile, |path| {
        CString::new(std::fs::read(path).unwrap()).unwrap()
    });
    unsafe { Module::load(ctx, &ptx) }.unwrap()
}

fn whole(b: &Buffer, bytes: usize) -> View<'_, Buffer> {
    b.view(0, bytes as u64, 4).unwrap()
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_ne_bytes()).collect()
}

fn words(b: &Buffer, n: usize) -> Vec<u32> {
    let mut out = vec![0; n * 4];
    download(whole(b, n * 4), &mut out).unwrap();
    let (words, _) = out.as_chunks();
    words.iter().map(|w| u32::from_ne_bytes(*w)).collect()
}

fn finish<'a>(stream: &'a Stream, record: impl FnOnce(&mut Batch<'a>) -> Result<(), Error>) {
    let (work, waited) = scope(stream, record).unwrap();
    work.unwrap();
    waited.unwrap();
}

fn current() -> sys::CUcontext {
    let mut context = ptr::null_mut();
    unsafe { sys::cuCtxGetCurrent(&mut context).result().unwrap() };
    context
}

#[test]
#[ignore = "requires NVRTC on the build host"]
fn offline_ptx() {
    std::fs::write("target/rebind.ptx", compile().as_bytes()).unwrap();
}

#[test]
#[ignore = "requires a machine without an NVIDIA driver"]
fn a_missing_driver_is_an_error() {
    assert!(matches!(Context::new(0), Err(Error::MissingDriver)));
}

#[test]
#[ignore = "requires CUDA and either NVRTC or REBIND_PTX"]
fn rebind() {
    let ctx = Context::new(0).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let module = module(&ctx);
    let add = module.pipeline(c"broadcast").unwrap();
    let consumer = module.pipeline(c"consume").unwrap();
    unsafe {
        let inputs: [_; 2] = std::array::from_fn(|_| Buffer::allocate(&ctx, BYTES).unwrap());
        let banks: [[Buffer; 3]; 2] = std::array::from_fn(|bank| {
            std::array::from_fn(|j| {
                let b = if j == 0 {
                    Buffer::import(&ctx, inputs[bank].native(), BYTES).unwrap()
                } else {
                    Buffer::allocate(&ctx, BYTES).unwrap()
                };
                let data = if j == 0 { input(bank) } else { GUARD };
                upload(whole(&b, BYTES), &bytes(&data.map(f32::to_bits))).unwrap();
                b
            })
        });
        let mut expected = [[GUARD; 2]; 2];
        let block = (128, 1, 1);
        for (bank, start, n) in RUNS {
            let [x, y, z] = &banks[bank];
            let offset = (start * 4) as u64;
            let size = (n * 4) as u64;
            let mut live = n as u32;
            let grid = (live.div_ceil(128), 1, 1);
            let mut count = 0;
            finish(&stream, |batch| {
                let before = allocations();
                batch.launch(
                    &add,
                    [
                        Arg::Buffer(x.view(offset, size, 256).unwrap()),
                        Arg::Buffer(y.view(offset, size, 256).unwrap()),
                        Arg::Bytes(&129u32.to_ne_bytes()),
                        Arg::Bytes(&live.to_ne_bytes()),
                    ],
                    grid,
                    block,
                    0,
                )?;
                count = allocations() - before;
                // Another library's launch on the same stream.
                let mut src = y.native() + offset;
                let mut dst = z.native() + offset;
                let mut params = [
                    ptr::from_mut(&mut src).cast(),
                    ptr::from_mut(&mut dst).cast(),
                    ptr::from_mut(&mut live).cast(),
                ];
                sys::cuLaunchKernel(
                    consumer.native(),
                    grid.0,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    stream.native(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
                .result()
                .unwrap();
                Ok(())
            });
            reference(&mut expected[bank], bank, start, n);
            for (b, want) in [y, z].into_iter().zip(&expected[bank]) {
                assert_eq!(words(b, WORDS), want.map(f32::to_bits));
            }
            println!("{n} active, {grid:?}, offset {offset}, guards OK, {count} Rust allocations");
            assert_eq!(count, 0);
        }
    }
}

#[test]
#[ignore = "requires CUDA and either NVRTC or REBIND_PTX"]
fn stream_work_runs_in_order_and_drains() {
    let ctx = Context::new(0).unwrap();
    assert!(current().is_null());
    let stream = Stream::new(&ctx).unwrap();
    let step = module(&ctx).pipeline(c"step").unwrap();
    let [x, y, extra] = [(); 3].map(|_| Buffer::allocate(&ctx, 32).unwrap());
    let mut status = HostBuffer::allocate(&ctx, 8).unwrap();
    assert!(matches!(
        HostBuffer::allocate(&ctx, 0),
        Err(Error::InvalidArgument)
    ));
    let n = 6u32.to_ne_bytes();
    unsafe {
        upload(whole(&extra, 32), &bytes(&[0, 1, 2, 3, 4, 5, 6, 7])).unwrap();
        let short = upload(whole(&extra, 32), &[0; 4]);
        assert!(matches!(short, Err(Error::InvalidArgument)));
        let before = allocations();
        finish(&stream, |batch| {
            assert_eq!(current(), ctx.native());
            batch.fill(whole(&x, 32), 3)?;
            batch.fill(whole(&y, 32), 0xffff_ffff)?;
            let (one, block) = ((1, 1, 1), (8, 1, 1));
            let args = [Arg::Buffer(whole(&x, 32)), Arg::Null, Arg::Bytes(&n)];
            batch.launch(&step, args, one, block, 0)?;
            let more = Arg::Buffer(whole(&extra, 32));
            let args = [Arg::Buffer(whole(&x, 32)), more, Arg::Bytes(&n)];
            batch.launch(&step, args, one, block, 0)?;
            batch.copy(x.view(4, 24, 4).unwrap(), y.view(8, 24, 4).unwrap())?;
            batch.read(y.view(8, 8, 4).unwrap(), &mut status)
        });
        assert_eq!(allocations() - before, 0);
        assert!(current().is_null());
        assert_eq!(status.bytes(), bytes(&[15, 16]));
        assert_eq!(words(&x, 8), [14, 15, 16, 17, 18, 19, 3, 3]);
        assert_eq!(words(&y, 8), [!0, !0, 15, 16, 17, 18, 19, 3]);

        let early = scope(&stream, |batch| {
            batch.fill(whole(&x, 32), 8).unwrap();
            Err::<(), _>("the caller's own error")
        });
        assert_eq!(early.unwrap(), (Err("the caller's own error"), Ok(())));
        assert_eq!(
            sys::cuStreamQuery(stream.native()),
            sys::CUresult::CUDA_SUCCESS
        );
        assert_eq!(words(&x, 8), [8; 8]);
        assert!(current().is_null());
    }
    std::thread::scope(|s| {
        let x = &x;
        s.spawn(move || finish(&stream, |b| unsafe { b.fill(whole(x, 32), 5) }));
    });
    assert_eq!(words(&x, 8), [5; 8]);
}

#[test]
#[ignore = "requires CUDA in a process of its own, which can't use the device afterwards"]
fn a_kernel_fault_is_reported() {
    let ctx = Context::new(0).unwrap();
    let stream = Stream::new(&ctx).unwrap();
    let step = module(&ctx).pipeline(c"step").unwrap();
    let (work, waited) = scope(&stream, |batch| {
        let args = [Arg::Null, Arg::Null, Arg::Bytes(&[8, 0, 0, 0])];
        unsafe { batch.launch(&step, args, (1, 1, 1), (8, 1, 1), 0).unwrap() };
        "still returned"
    })
    .unwrap();
    println!("{waited:?}");
    assert_eq!(work, "still returned");
    assert!(waited.is_err());
}
