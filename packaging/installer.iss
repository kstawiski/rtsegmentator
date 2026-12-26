; Installer for one user, without administrator rights. packaging/build.py passes Version, Source and Icon.
[Setup]
AppId={{6D0C2B6E-5C0B-4B0E-9E0C-3B1B7D7C4A51}
AppName=RTsegmentator
AppVersion={#Version}
AppVerName=RTsegmentator {#Version}
AppPublisher=RTsegmentator contributors
AppPublisherURL=https://github.com/kstawiski/rtsegmentator
AppSupportURL=https://kstawiski.github.io/rtsegmentator/desktop/
VersionInfoVersion={#Version}
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\RTsegmentator
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
AppMutex=RTsegmentator-running
SetupIconFile={#Icon}
UninstallDisplayIcon={app}\RTsegmentator.exe
UninstallDisplayName=RTsegmentator
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
#ifdef Sign
; Setup and the uninstaller. Each login code works once and is replaced after 30 seconds.
SignTool=ssign
SignToolRetryCount=4
SignToolRetryDelay=40000
#endif

[Tasks]
Name: desktopicon; Description: "Create a &desktop shortcut"; Flags: unchecked

[InstallDelete]
; Files of an earlier version that this one no longer has.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#Source}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\RTsegmentator"; Filename: "{app}\RTsegmentator.exe"
Name: "{autodesktop}\RTsegmentator"; Filename: "{app}\RTsegmentator.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\RTsegmentator.exe"; Description: "Open RTsegmentator"; Flags: nowait postinstall skipifsilent

[Code]
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Data: String;
begin
  Data := ExpandConstant('{localappdata}\RTsegmentator');
  if (CurUninstallStep = usPostUninstall) and DirExists(Data) then
    if SuppressibleMsgBox('Do you also want to delete your jobs, results, settings and downloaded models?' + #13#10#13#10 +
        'They are in ' + Data + '. Choose No to keep them for a later installation.',
        mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES then
      DelTree(Data, True, True, True);
end;
