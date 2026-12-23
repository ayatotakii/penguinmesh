//! Long computations that go on while the window stays in use.
//!
//! What is computed is a [`Task`] (they are in [`crate::tasks`]);
//! [`start`] takes one and gives a [`Running`] to ask for its progress and
//! its result. On the desktop the task runs on a thread of its own. A web
//! page has no threads: there it is sent to a worker of the browser, a
//! second copy of this program that the page talks to in messages, which
//! is why a task and its result can be written as bytes.

use serde::Serialize;
use serde::de::DeserializeOwned;

/// A long computation: the value holds all it computes from.
pub trait Task: Serialize + DeserializeOwned + Send + 'static {
    /// How far it has come.
    type Progress: Serialize + DeserializeOwned + Clone + Default + Send + 'static;
    type Output: Serialize + DeserializeOwned + Send + 'static;
    /// What a web page calls the task when it sends one to its worker: no
    /// two tasks have the same.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    const NAME: &'static str;

    /// Compute. `watch` is told the progress many times a second; when it
    /// returns false, nobody waits for the result any more.
    fn run(self, watch: &mut dyn FnMut(Self::Progress) -> bool) -> Self::Output;
}

/// What has become of a task.
pub enum Poll<O> {
    /// It is still running.
    Pending,
    Done(O),
    /// It stopped without a result; why, if that is known.
    Lost(Option<String>),
}

/// A task, its progress or its result as bytes, every field by its name:
/// some are left out when they are empty, as the reports of `pmesh` have
/// them. Only a web page sends anything; the tests of the desktop see
/// that nothing changes on the way.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub fn to_bytes(what: &impl Serialize) -> Result<Vec<u8>, String> {
    rmp_serde::to_vec_named(what).map_err(|e| e.to_string())
}

/// What [`to_bytes`] wrote.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
pub fn from_bytes<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, String> {
    rmp_serde::from_slice(bytes).map_err(|e| e.to_string())
}

#[cfg(not(target_arch = "wasm32"))]
pub use desktop::{Running, start};
#[cfg(target_arch = "wasm32")]
pub use web::{Running, serve, start, work_for_page};

#[cfg(not(target_arch = "wasm32"))]
mod desktop {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{Receiver, TryRecvError, channel};
    use std::sync::{Arc, Mutex};

    use super::{Poll, Task};

    /// A task on its thread. Dropping it asks the task to stop.
    pub struct Running<T: Task> {
        result: Receiver<T::Output>,
        progress: Arc<Mutex<T::Progress>>,
        cancel: Arc<AtomicBool>,
    }

    /// Start `task` on a thread of its own.
    pub fn start<T: Task>(task: T) -> Running<T> {
        let (sender, result) = channel();
        let progress = Arc::new(Mutex::new(T::Progress::default()));
        let cancel = Arc::new(AtomicBool::new(false));
        let (shown, stop) = (progress.clone(), cancel.clone());
        std::thread::spawn(move || {
            let mut watch = |now: T::Progress| {
                if let Ok(mut slot) = shown.lock() {
                    *slot = now;
                }
                !stop.load(Ordering::Relaxed)
            };
            // Nobody listens any more if the task was dropped meanwhile.
            let _ = sender.send(task.run(&mut watch));
        });
        Running {
            result,
            progress,
            cancel,
        }
    }

    impl<T: Task> Running<T> {
        pub fn progress(&self) -> Option<T::Progress> {
            self.progress.lock().ok().map(|progress| progress.clone())
        }

        /// The result, once: after `Done` or `Lost` there is nothing more
        /// to ask.
        pub fn poll(&self) -> Poll<T::Output> {
            match self.result.try_recv() {
                Ok(output) => Poll::Done(output),
                Err(TryRecvError::Empty) => Poll::Pending,
                Err(TryRecvError::Disconnected) => Poll::Lost(None),
            }
        }
    }

    impl<T: Task> Drop for Running<T> {
        fn drop(&mut self) {
            // Nobody waits for the result any more: do not let it run on.
            self.cancel.store(true, Ordering::Relaxed);
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    use std::cell::RefCell;
    use std::rc::Rc;

    use js_sys::{Array, Uint8Array};
    use wasm_bindgen::prelude::*;
    use web_sys::{DedicatedWorkerGlobalScope, ErrorEvent, MessageEvent, Worker};

    use super::{Poll, Task};

    #[wasm_bindgen]
    extern "C" {
        /// The address of the JavaScript that loads this program: a worker
        /// loads the same.
        #[wasm_bindgen(thread_local_v2, js_namespace = ["import", "meta"], js_name = url)]
        static LOADER: String;
    }

    /// The least time between two messages of progress, in milliseconds.
    const PROGRESS_EVERY: f64 = 50.0;

    /// What the page knows of a task.
    struct Known<T: Task> {
        progress: T::Progress,
        /// The result, or why there is none, until it is asked for.
        outcome: Option<Result<T::Output, String>>,
        /// It has been asked for.
        taken: bool,
    }

    /// A task in a worker of the browser. Dropping it ends the worker.
    pub struct Running<T: Task> {
        known: Rc<RefCell<Known<T>>>,
        worker: Option<Worker>,
        // The worker calls these for as long as it lives.
        _on_message: Option<Closure<dyn FnMut(MessageEvent)>>,
        _on_error: Option<Closure<dyn FnMut(ErrorEvent)>>,
    }

    /// Start `task` in a worker of its own. If the browser gives none,
    /// the task is done here before this returns, and the page does not
    /// respond meanwhile.
    pub fn start<T: Task>(task: T) -> Running<T> {
        let known = Rc::new(RefCell::new(Known {
            progress: T::Progress::default(),
            outcome: None,
            taken: false,
        }));
        match hire(&task, &known) {
            Ok((worker, on_message, on_error)) => Running {
                known,
                worker: Some(worker),
                _on_message: Some(on_message),
                _on_error: Some(on_error),
            },
            Err(why) => {
                web_sys::console::warn_2(&"PenguinMesh computes in the page:".into(), &why);
                let output = task.run(&mut |_| true);
                known.borrow_mut().outcome = Some(Ok(output));
                Running {
                    known,
                    worker: None,
                    _on_message: None,
                    _on_error: None,
                }
            }
        }
    }

    type Hired = (
        Worker,
        Closure<dyn FnMut(MessageEvent)>,
        Closure<dyn FnMut(ErrorEvent)>,
    );

    /// Start a worker and send it `task`.
    fn hire<T: Task>(task: &T, known: &Rc<RefCell<Known<T>>>) -> Result<Hired, JsValue> {
        let bytes = super::to_bytes(task)?;
        let worker = worker()?;

        let (heard, ended) = (known.clone(), worker.clone());
        let on_message = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| {
            let message = Array::from(&event.data());
            let kind = message.get(0).as_string().unwrap_or_default();
            let mut known = heard.borrow_mut();
            let outcome = match kind.as_str() {
                "progress" => {
                    let bytes = Uint8Array::new(&message.get(1)).to_vec();
                    if let Ok(progress) = super::from_bytes(&bytes) {
                        known.progress = progress;
                    }
                    return;
                }
                "output" => {
                    let bytes = Uint8Array::new(&message.get(1)).to_vec();
                    super::from_bytes(&bytes).map_err(|e| format!("its result is unreadable ({e})"))
                }
                _ => Err(message.get(1).as_string().unwrap_or_default()),
            };
            known.outcome = Some(outcome);
            // The worker has nothing more to do; its memory goes with it.
            ended.terminate();
            crate::web::repaint();
        });
        worker.set_onmessage(Some(on_message.as_ref().unchecked_ref()));

        let (heard, ended) = (known.clone(), worker.clone());
        let on_error = Closure::<dyn FnMut(ErrorEvent)>::new(move |event: ErrorEvent| {
            let mut known = heard.borrow_mut();
            // A panic was told in a message before this.
            if known.outcome.is_none() {
                known.outcome = Some(Err(event.message()));
            }
            ended.terminate();
            crate::web::repaint();
        });
        worker.set_onerror(Some(on_error.as_ref().unchecked_ref()));

        let bytes = Uint8Array::from(&bytes[..]);
        let message = Array::of3(&wasm_bindgen::module(), &T::NAME.into(), &bytes);
        if let Err(why) = worker.post_message_with_transfer(&message, &Array::of1(&bytes.buffer()))
        {
            worker.terminate();
            return Err(why);
        }
        Ok((worker, on_message, on_error))
    }

    /// A worker that loads this program at its first message, the compiled
    /// program being the first thing in the message, and then gives the
    /// message to the program ([`work_for_page`] listens).
    fn worker() -> Result<Worker, JsValue> {
        let loader = js_sys::JSON::stringify(&LOADER.with(String::clone).into())?;
        let script = format!(
            "self.onmessage = (event) => {{
                const first = self.onmessage;
                import({loader})
                    .then((program) => program.default({{ module_or_path: event.data[0] }}))
                    .then(() => {{
                        if (self.onmessage === first) throw 'the program did not start';
                        self.onmessage(event);
                    }})
                    .catch((why) => self.postMessage(['failed', String(why)]));
            }};"
        );
        let options = web_sys::BlobPropertyBag::new();
        options.set_type("text/javascript");
        let blob = web_sys::Blob::new_with_str_sequence_and_options(
            &Array::of1(&script.into()),
            &options,
        )?;
        let address = web_sys::Url::create_object_url_with_blob(&blob)?;
        let options = web_sys::WorkerOptions::new();
        options.set_type(web_sys::WorkerType::Module);
        let worker = Worker::new_with_options(&address, &options);
        // The worker has its script once it is made.
        let _ = web_sys::Url::revoke_object_url(&address);
        worker
    }

    impl<T: Task> Running<T> {
        pub fn progress(&self) -> Option<T::Progress> {
            Some(self.known.borrow().progress.clone())
        }

        /// The result, once: after `Done` or `Lost` there is nothing more
        /// to ask.
        pub fn poll(&self) -> Poll<T::Output> {
            let mut known = self.known.borrow_mut();
            match known.outcome.take() {
                Some(Ok(output)) => {
                    known.taken = true;
                    Poll::Done(output)
                }
                Some(Err(why)) => {
                    known.taken = true;
                    Poll::Lost(Some(why))
                }
                None if known.taken => Poll::Lost(None),
                None => Poll::Pending,
            }
        }
    }

    impl<T: Task> Drop for Running<T> {
        fn drop(&mut self) {
            // Nobody waits for the result any more: the work ends here.
            if let Some(worker) = &self.worker {
                worker.set_onmessage(None);
                worker.set_onerror(None);
                worker.terminate();
            }
        }
    }

    /// Do the task that `bytes` hold and give its result as bytes. `tell`
    /// takes the progress as bytes, some times a second.
    pub fn serve<T: Task>(bytes: &[u8], tell: &mut dyn FnMut(Vec<u8>)) -> Result<Vec<u8>, String> {
        let task: T =
            super::from_bytes(bytes).map_err(|e| format!("the task is unreadable ({e})"))?;
        let mut told = f64::NEG_INFINITY;
        let output = task.run(&mut |progress| {
            let now = js_sys::Date::now();
            if now - told >= PROGRESS_EVERY {
                told = now;
                if let Ok(bytes) = super::to_bytes(&progress) {
                    tell(bytes);
                }
            }
            // The page ends the worker when nobody waits any more.
            true
        });
        super::to_bytes(&output).map_err(|e| format!("the result cannot be sent ({e})"))
    }

    /// If this program was started as a worker of a page, listen for the
    /// task of the page, do it and send the result. Returns whether it
    /// was: a worker opens no window.
    pub fn work_for_page() -> bool {
        let Ok(scope) = js_sys::global().dyn_into::<DedicatedWorkerGlobalScope>() else {
            return false;
        };
        let send = {
            let scope = scope.clone();
            move |kind: &str, what: JsValue| {
                let _ = scope.post_message(&Array::of2(&kind.into(), &what));
            }
        };
        // A panic ends the program for good: the page is told why.
        let failed = send.clone();
        std::panic::set_hook(Box::new(move |info| {
            failed("failed", info.to_string().into());
        }));
        let on_message = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| {
            let message = Array::from(&event.data());
            let name = message.get(1).as_string().unwrap_or_default();
            let bytes = Uint8Array::new(&message.get(2)).to_vec();
            let mut tell = |bytes: Vec<u8>| send("progress", Uint8Array::from(&bytes[..]).into());
            match crate::tasks::serve(&name, &bytes, &mut tell) {
                Ok(output) => send("output", Uint8Array::from(&output[..]).into()),
                Err(why) => send("failed", why.into()),
            }
        });
        scope.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
        // It listens for as long as the worker lives.
        on_message.forget();
        true
    }
}
