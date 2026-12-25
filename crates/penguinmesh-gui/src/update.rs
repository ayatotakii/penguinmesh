//! Help › Check for updates: whether a newer release than this program is
//! out. Nothing is asked of the network but when the user chooses it, and
//! nothing is downloaded or installed: the user is shown where the new
//! release is. A web page has no check: it is the latest release whenever
//! it is opened.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{Receiver, channel};

/// The version of this program.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Where the source and the releases are.
pub const REPOSITORY: &str = "https://github.com/ayatotakii/penguinmesh";

/// The page a new release is downloaded from.
pub const DOWNLOAD_PAGE: &str = "https://ayatotakii.github.io/penguinmesh/";

/// The address that GitHub redirects to the page of the latest release,
/// whose last part is the tag of the release.
const LATEST: &str = "https://github.com/ayatotakii/penguinmesh/releases/latest";

/// What a check found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Found {
    /// No release is newer than this program.
    Latest,
    /// A newer release, by its version.
    Newer(String),
    /// The check could not be made, and why.
    Failed(String),
}

/// The version in the address of the page of a release
/// (`…/releases/tag/v0.2.0`), as its three numbers.
fn version_of_release(address: &str) -> Option<[u64; 3]> {
    let (_, tag) = address.rsplit_once("/releases/tag/")?;
    version(tag.strip_prefix('v')?)
}

/// The three numbers of a version (`0.2.0`).
fn version(text: &str) -> Option<[u64; 3]> {
    let mut parts = text.split('.');
    let mut numbers = [0; 3];
    for number in &mut numbers {
        *number = parts.next()?.parse().ok()?;
    }
    parts.next().is_none().then_some(numbers)
}

/// What the address of the latest release tells a program of the version
/// `current`.
fn compare(address: &str, current: &str) -> Found {
    let (Some(latest), Some(current)) = (version_of_release(address), version(current)) else {
        return Found::Failed("The latest release was not found.".to_string());
    };
    if latest > current {
        Found::Newer(format!("{}.{}.{}", latest[0], latest[1], latest[2]))
    } else {
        Found::Latest
    }
}

/// Ask GitHub where the latest release is.
#[cfg(not(target_arch = "wasm32"))]
fn latest_release() -> Result<String, String> {
    use ureq::tls::{RootCerts, TlsConfig};
    // rustls marks ring as deprecated for having no post-quantum key
    // exchange. What is read here is the public address of a release, and
    // ring is all Rust and assembly to build, with licenses that the
    // releases accept (about.toml).
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();
    let tls = TlsConfig::builder()
        .root_certs(RootCerts::PlatformVerifier)
        .unversioned_rustls_crypto_provider(std::sync::Arc::new(provider))
        .build();
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .tls_config(tls)
        .user_agent(concat!("pmesh-gui/", env!("CARGO_PKG_VERSION")))
        .timeout_global(Some(std::time::Duration::from_secs(20)))
        // The answer wanted is the redirection itself.
        .max_redirects(0)
        .max_redirects_will_error(false)
        .http_status_as_error(false)
        .build()
        .into();
    let response = agent.get(LATEST).call().map_err(|e| e.to_string())?;
    let location = response
        .headers()
        .get("location")
        .and_then(|value| value.to_str().ok());
    match location {
        Some(location) => Ok(location.to_string()),
        None => Err(format!("GitHub answered {}.", response.status())),
    }
}

/// Start a check on a thread of its own; `done` is called when what it
/// found can be received.
#[cfg(not(target_arch = "wasm32"))]
pub fn check(done: impl FnOnce() + Send + 'static) -> Receiver<Found> {
    let (sender, receiver) = channel();
    std::thread::spawn(move || {
        let found = match latest_release() {
            Ok(address) => compare(&address, VERSION),
            Err(why) => Found::Failed(why),
        };
        // Nobody receives when the window has closed.
        let _ = sender.send(found);
        done();
    });
    receiver
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_release_is_newer_by_its_numbers_and_not_by_its_text() {
        let page = |tag: &str| format!("{REPOSITORY}/releases/tag/{tag}");
        assert_eq!(
            compare(&page("v0.2.0"), "0.1.0"),
            Found::Newer("0.2.0".to_string())
        );
        assert_eq!(
            compare(&page("v0.10.0"), "0.9.3"),
            Found::Newer("0.10.0".to_string())
        );
        assert_eq!(compare(&page("v0.2.0"), "0.2.0"), Found::Latest);
        assert_eq!(compare(&page("v0.2.0"), "0.3.0"), Found::Latest);
        // With no release, GitHub redirects to the list of releases.
        assert!(matches!(
            compare(&format!("{REPOSITORY}/releases"), "0.1.0"),
            Found::Failed(_)
        ));
        assert!(matches!(
            compare(&page("nightly"), "0.1.0"),
            Found::Failed(_)
        ));
    }

    /// Asks GitHub: run by hand (`cargo test -p penguinmesh-gui -- --ignored`).
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore]
    fn the_latest_release_is_found_on_github() {
        let address = latest_release().unwrap();
        assert!(version_of_release(&address).is_some(), "{address}");
    }
}
