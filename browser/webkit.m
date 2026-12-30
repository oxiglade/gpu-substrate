// Opens a page in WKWebView, the engine Safari uses, without needing Safari itself.
#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
@interface Watch : NSObject <WKNavigationDelegate>
@end
@implementation Watch
- (void)webView:(WKWebView *)v didFinishNavigation:(WKNavigation *)n { fprintf(stderr, "loaded\n"); }
- (void)webView:(WKWebView *)v didFailProvisionalNavigation:(WKNavigation *)n withError:(NSError *)e { fprintf(stderr, "failed %s\n", e.description.UTF8String); exit(3); }
- (void)webViewWebContentProcessDidTerminate:(WKWebView *)v { fprintf(stderr, "web content process ended\n"); exit(4); }
@end
int main(int argc, char **argv) {
  @autoreleasepool {
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    WKWebViewConfiguration *config = [WKWebViewConfiguration new];
    config.websiteDataStore = WKWebsiteDataStore.nonPersistentDataStore;
    if (@available(macOS 14.0, *)) config.preferences.inactiveSchedulingPolicy = WKInactiveSchedulingPolicyNone;
    NSRect frame = NSMakeRect(0, 0, 1280, 720);
    WKWebView *view = [[WKWebView alloc] initWithFrame:frame configuration:config];
    Watch *watch = [Watch new];
    view.navigationDelegate = watch;
    NSWindow *window = [[NSWindow alloc] initWithContentRect:frame styleMask:NSWindowStyleMaskBorderless backing:NSBackingStoreBuffered defer:NO];
    window.contentView = view;
    [window orderFrontRegardless];
    [view loadRequest:[NSURLRequest requestWithURL:[NSURL URLWithString:@(argv[1])]]];
    [NSApp run];
  }
}
