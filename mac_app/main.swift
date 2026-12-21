// Added by dai10512 (2026) for the Apple Silicon port. Licensed under the Tencent Hunyuan 3D 2.0 Community License (see LICENSE).
//
// Hunyuan3D.app: starts gradio_app.py on 127.0.0.1 and shows it in its own window (no browser bar).
// Closing the window quits the app and stops the server it started.
// The repository path is read from Info.plist (HYRepoPath), written by build.sh.

import Cocoa
import WebKit

let port = 8080
let url = URL(string: "http://127.0.0.1:\(port)/")!

final class AppDelegate: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate {
    var window: NSWindow!
    var web: WKWebView!
    var server: Process?
    var timer: Timer?
    var tries = 0

    func applicationDidFinishLaunching(_ note: Notification) {
        buildMenu()
        let cfg = WKWebViewConfiguration()
        web = WKWebView(frame: .zero, configuration: cfg)
        web.navigationDelegate = self
        web.uiDelegate = self
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1400, height: 950),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "Hunyuan3D (Mac)"
        window.contentView = web
        window.center()
        window.setFrameAutosaveName("Hunyuan3DMain")
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        showMessage("Starting Hunyuan3D-2… (first start loads the models, about 1–2 minutes)")

        isUp { up in
            if !up { self.startServer() }
            self.waitForServer()
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ note: Notification) {
        guard let p = server, p.isRunning else { return }
        kill(-p.processIdentifier, SIGTERM)   // the server runs in its own process group
        p.terminate()
        let deadline = Date().addingTimeInterval(5)
        while p.isRunning && Date() < deadline { usleep(100_000) }
        if p.isRunning { kill(-p.processIdentifier, SIGKILL) }
    }

    // MARK: server

    func repoPath() -> String {
        if let p = Bundle.main.object(forInfoDictionaryKey: "HYRepoPath") as? String { return p }
        return NSHomeDirectory() + "/project/hunyuan3d-2-mac"
    }

    func startServer() {
        let repo = repoPath()
        let log = NSHomeDirectory() + "/Library/Logs/Hunyuan3D.log"
        FileManager.default.createFile(atPath: log, contents: nil)
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/zsh")
        // setpgid via exec so the whole tree can be stopped with one signal
        p.arguments = ["-c", """
            cd "$HY" && exec perl -e 'setpgrp(0,0); exec @ARGV' .venv/bin/python gradio_app.py \
              --model_path tencent/Hunyuan3D-2 --subfolder hunyuan3d-dit-v2-0-turbo \
              --texgen_model_path tencent/Hunyuan3D-2 --device mps --enable_flashvdm \
              --host 127.0.0.1 --port \(port)
            """]
        var env = ProcessInfo.processInfo.environment
        env["HY"] = repo
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        env["GRADIO_ANALYTICS_ENABLED"] = "False"
        p.environment = env
        if let h = FileHandle(forWritingAtPath: log) { p.standardOutput = h; p.standardError = h }
        p.terminationHandler = { proc in
            DispatchQueue.main.async {
                if self.timer != nil {
                    self.timer?.invalidate(); self.timer = nil
                    self.showMessage("The server stopped (exit \(proc.terminationStatus)). See ~/Library/Logs/Hunyuan3D.log")
                }
            }
        }
        do { try p.run(); server = p } catch {
            showMessage("Could not start the server in \(repo): \(error.localizedDescription)")
        }
    }

    func isUp(_ done: @escaping (Bool) -> Void) {
        var req = URLRequest(url: url); req.timeoutInterval = 1
        URLSession.shared.dataTask(with: req) { _, resp, _ in
            let ok = (resp as? HTTPURLResponse).map { $0.statusCode < 500 } ?? false
            DispatchQueue.main.async { done(ok) }
        }.resume()
    }

    func waitForServer() {
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { _ in
            self.tries += 1
            if self.tries > 600 {
                self.timer?.invalidate(); self.timer = nil
                self.showMessage("Timed out. See ~/Library/Logs/Hunyuan3D.log"); return
            }
            self.isUp { up in
                guard up, self.timer != nil else { return }
                self.timer?.invalidate(); self.timer = nil
                self.web.load(URLRequest(url: url))
            }
        }
    }

    func showMessage(_ text: String) {
        let html = "<html><body style='font:16px -apple-system;display:flex;align-items:center;justify-content:center;height:90vh;color:#444'>\(text)</body></html>"
        web.loadHTMLString(html, baseURL: nil)
    }

    // MARK: web view: links, file pickers, downloads

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if action.shouldPerformDownload { decisionHandler(.download); return }
        if let u = action.request.url, let host = u.host, host != "127.0.0.1", u.scheme?.hasPrefix("http") == true,
           action.navigationType == .linkActivated {
            NSWorkspace.shared.open(u); decisionHandler(.cancel); return   // outside links go to the normal browser
        }
        decisionHandler(.allow)
    }

    func webView(_ webView: WKWebView, decidePolicyFor response: WKNavigationResponse,
                 decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void) {
        decisionHandler(response.canShowMIMEType ? .allow : .download)
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) { download.delegate = self }
    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) { download.delegate = self }

    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse, suggestedFilename: String,
                  completionHandler: @escaping (URL?) -> Void) {
        let dir = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask)[0]
        var dest = dir.appendingPathComponent(suggestedFilename)
        var n = 1
        while FileManager.default.fileExists(atPath: dest.path) {
            let base = (suggestedFilename as NSString).deletingPathExtension
            let ext = (suggestedFilename as NSString).pathExtension
            dest = dir.appendingPathComponent("\(base) (\(n))" + (ext.isEmpty ? "" : ".\(ext)")); n += 1
        }
        completionHandler(dest)
    }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = false
        panel.beginSheetModal(for: window) { r in completionHandler(r == .OK ? panel.urls : nil) }
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for action: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let u = action.request.url { NSWorkspace.shared.open(u) }   // target=_blank → normal browser
        return nil
    }

    // MARK: menu (Cmd+Q, copy/paste, reload)

    func buildMenu() {
        let main = NSMenu()
        let appItem = NSMenuItem(); main.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Reload", action: #selector(reload), keyEquivalent: "r")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Quit Hunyuan3D", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        let editItem = NSMenuItem(); main.addItem(editItem)
        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editItem.submenu = edit
        NSApp.mainMenu = main
    }

    @objc func reload() { web.reload() }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
